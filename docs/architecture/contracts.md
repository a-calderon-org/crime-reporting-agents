# Conceptual Contracts

This document describes the contracts through which components interact and the responsibilities each contract carries. The domain contracts (`src/domain/`), the model abstraction contracts (`src/contracts/models/`), the agent and skill contracts (`src/contracts/agents/`, `src/contracts/skills/`), the orchestration contracts (`src/contracts/orchestration/`), the input and conversation contracts (`src/contracts/inputs/`, `src/contracts/conversation/`), the configuration and experiment contracts (`src/contracts/configuration/`, `src/contracts/experiments/`), and the execution trace and error contracts (`src/contracts/trace/`, `src/contracts/errors/`) are implemented and are described as built. Every other contract below is conceptual: no Python classes exist for it, and its names and fields are not final. Contracts are defined and tested in Phase 02; see [overview.md](overview.md#status-terminology) for status terminology.

Domain, model, agent, skill, orchestration, input, conversation, configuration, experiment, trace, and error contract names (for example `CaseFact`, `AgentRequest`, or `OrchestrationRequest`) are the names of the implemented classes. Identifiers of other contracts written in code font are **provisional contract names**: they fix vocabulary for the documentation and may change when those contracts are implemented.

## Contract Principles

- A contract states what a component promises to provide or accept, not how it does so.
- Contracts depend on no concrete component. They sit at the bottom of the [dependency graph](components.md#dependency-direction).
- Contracts are expressed in Python for single-process, programmatic use.
- Each contract is introduced together with its contract tests.

## Domain Contracts

Status: **Implemented** (Phase 02, work item CRA-28) in `src/domain/`. The entities are immutable, structurally validated, and use only the Python standard library. They import no provider, agent, orchestrator, evaluator, exporter, or legacy model module.

| Contract | Module | Represents |
|---|---|---|
| `InputArtifact` | `artifacts.py` | One original or derived input (text, audio, form, or document) with its source reference and language. |
| `FactObservation` | `facts.py` | One piece of information attributed to one source artifact, with its evidence status. |
| `CaseFact` | `facts.py` | One extensible piece of case information, its information status, and its observations. |
| `CaseContext` | `case.py` | An immutable snapshot of the consolidated information about one case. |
| `ClarificationRequest` | `clarification.py` | A request for additional information about specific facts, and its resolution state. |
| `ConversationState` | `conversation.py` | Where an interaction stands: stage, collected input, and clarification requests. |
| `ReportSection` | `report.py` | Generated narrative for one section, with references to the facts it draws on. |
| `ReportDocument` | `report.py` | An ordered report with an explicit completeness definition, independent of any output format. |

Controlled categories live in `enums.py`; immutable structured values in `values.py`. Report types, fact keys, and section types are open strings, not enumerations.

### Fields

| Contract | Fields |
|---|---|
| `InputArtifact` | `artifact_id`, `kind: InputKind`, `source_reference`, `language`, `content`, `content_reference`, `media_type`, `derived_from` |
| `FactObservation` | `observation_id`, `value`, `source_artifact_id`, `evidence_status: EvidenceStatus`, `source_locator`, `verification_reference` |
| `CaseFact` | `fact_id`, `key`, `status: InformationStatus`, `observations`, `selected_observation_id`, `resolution_reference` |
| `CaseContext` | `case_id`, `report_type`, `revision`, `artifacts`, `facts` |
| `ClarificationRequest` | `request_id`, `case_id`, `target_fact_ids`, `question`, `status: ClarificationStatus`, `response_artifact_ids`, `resolution_note` |
| `ConversationState` | `conversation_id`, `case_id`, `context_revision`, `stage: ConversationStage`, `collected_artifact_ids`, `clarification_requests` |
| `ReportSection` | `section_id`, `section_type`, `content`, `source_fact_ids` |
| `ReportDocument` | `report_id`, `case_id`, `context_revision`, `report_type`, `language`, `sections`, `required_section_types`, `status: ReportStatus` |

### Enumerations

All members are string-valued with stable lowercase values (for example `pending_clarification`).

| Enumeration | Members |
|---|---|
| `InformationStatus` | `SUPPLIED`, `UNKNOWN`, `CONTRADICTORY`, `PENDING_CLARIFICATION`, `NOT_APPLICABLE` |
| `EvidenceStatus` | `REPORTED`, `VERIFIED`, `UNVERIFIED` |
| `InputKind` | `TEXT`, `AUDIO`, `FORM`, `DOCUMENT` |
| `ClarificationStatus` | `OPEN`, `RESOLVED`, `UNRESOLVED`, `CANCELLED` |
| `ConversationStage` | `COLLECTING_INPUT`, `CONSOLIDATING_CONTEXT`, `CLARIFYING`, `GENERATING_SECTIONS`, `ASSEMBLING_REPORT`, `COMPLETED`, `FAILED`, `CANCELLED` |
| `ReportStatus` | `PARTIAL`, `COMPLETE` |

`COMPLETED` refers to completion of the structured report workflow; export is outside it.

### Relationships

```text
CaseContext ──┬── InputArtifact[]            (derived_from → other artifacts of the context)
              └── CaseFact[] ── FactObservation[] ── source_artifact_id → InputArtifact
ConversationState ── ClarificationRequest[]  (target_fact_ids → CaseFact.fact_id, by reference)
ReportDocument ── ReportSection[]            (source_fact_ids → CaseFact.fact_id, by reference)
```

`ConversationState` and `ReportDocument` refer to a case by `case_id` and `context_revision`. They do not embed the `CaseContext`.

### Information Status

A `CaseFact` is always in exactly one of the following states. The distinction is part of the data, not a convention in prose. Missing information is never inferred from a value being `False`, `0`, empty, or `None`.

| State | Meaning | Structural rule |
|---|---|---|
| Supplied | Stated by a user or input source. | At least one observation. One observation is the unambiguous value. Several require an explicit `selected_observation_id` and a `resolution_reference`, and all observations are kept. |
| Unknown | Not provided. | No observations and no selection. |
| Contradictory | Two or more sources conflict. | At least two observations, none selected. |
| Pending clarification | A clarification request is open for it. | Any number of earlier observations are kept, none selected. |
| Not applicable | Does not apply to this case. | No observations and no selection. Distinct from Unknown. |

Generated narrative is not a case-fact state. It belongs to a `ReportSection`, which keeps it separate from source information.

The domain does not detect or resolve conflicts, and equal values are never treated as agreement. When a clarification ends without resolving a gap or conflict, the later conversation workflow represents the information explicitly as Unknown or Contradictory. That workflow is not implemented.

### Provenance Rules

- Every observation identifies the input artifact it came from (`source_artifact_id`), and optionally the location within it (`source_locator`).
- A **reported statement** (what someone said) is distinct from an **independently verified fact**. `EvidenceStatus` is declared by whoever supplies the observation. A constructor never infers it, and it is not derived from the information status.
- `VERIFIED` requires a `verification_reference`, and only `VERIFIED` observations may carry one. The reference records attribution only. It does not show that a verification took place.
- Generated content never silently becomes authoritative source information. A `ReportSection` is not an observation, and no domain entity converts one into the other.
- Unresolved information stays represented as unresolved.

### Immutable Values

All domain entities are frozen dataclasses. Because `frozen=True` is shallow, every collection and structured value is also converted on construction:

- Sequences become tuples, and mappings become `FrozenMap`, an immutable, hashable mapping with `str` keys. Inputs are copied, so later changes to a caller's list or dictionary never reach an entity.
- A structured value is `None`, `bool`, `int`, a finite `float`, `str`, a tuple of structured values, or a `FrozenMap`. Anything else, including `bytes`, sets, arbitrary objects, non-finite numbers, non-`str` keys, and self-referencing containers, is rejected.
- Booleans, numbers, strings, `None`, and empty collections keep their stored types. Equality follows Python semantics, so `True == 1`; it must not be read as semantic agreement.
- A top-level `FactObservation.value` may not be `None`, because missing information is expressed through `InformationStatus`. `None` is allowed inside structures.

### Structural Validation

Wrong types raise `TypeError`. Well-typed but structurally invalid values raise `ValueError`. Nothing is silently coerced, including enumeration values passed as strings.

- **Identifiers** (ids, keys, report and section types, languages) are non-empty printable strings without surrounding whitespace. They are assigned by the caller. No constructor generates identifiers or timestamps.
- **`InputArtifact`:** text keeps its exact text and is not blank; forms keep a structured mapping; audio and document artifacts require a `content_reference` and embed no content; text and form artifacts carry no `content_reference`. References must not embed credentials (a structural heuristic, not a secret scanner). `derived_from` has no duplicates and never names the artifact itself. Nothing is read, resolved, transcribed, or extracted.
- **`CaseContext`:** unique artifact identifiers, fact identifiers, and fact keys; every observation source and every derivation source resolves within the snapshot; derivation chains are acyclic; `revision` is a non-negative integer. A changed context is a new snapshot constructed by the caller. Revisions are not managed automatically.
- **`ClarificationRequest`:** at least one unique target fact; a non-blank question; `RESOLVED` requires a response artifact; `OPEN` carries no `resolution_note`; `UNRESOLVED` stays distinct from `CANCELLED`.
- **`ConversationState`:** unique request identifiers; every request belongs to the same case; `COMPLETED`, `FAILED`, and `CANCELLED` states hold no open request. A request's status is never inferred from the stage, and no stage transition is enforced.
- **`ReportSection`:** carries no agent, model, or provider attribution. Source fact references are unique. Narrative may be empty for an unwritten section.
- **`ReportDocument`:** section order is preserved; section identifiers are unique. `COMPLETE` requires a non-empty `required_section_types` and, for every required type, at least one section of that type with non-empty narrative in all sections of that type. `PARTIAL` permits missing or empty required sections. No section type is required for every report. Completeness is structural and says nothing about factual, linguistic, or legal correctness.

An entity does not resolve references to information it does not own. For example, `ReportSection.source_fact_ids` and `ClarificationRequest.target_fact_ids` are checked against a `CaseContext` only by a composition boundary: the [conversation snapshot](#conversation-snapshot) and the orchestration request check clarification references, while report section references await report assembly.

### Not Implemented

The domain contracts hold data and structural invariants only. There is no case repository or persistence, context consolidation or update service, automatic revision management, conflict detection, clarification question generation, conversation history storage, stage transition enforcement, report assembly, serialization, rendering, export, or quality evaluation. See [overview.md](overview.md#current-implementation-status).

### Running the Domain Tests

The contract tests are in `tests/domain/` and use Pytest from `requirements-dev.txt`. From the repository root:

```bash
python -m pytest tests/domain
```

## Model Abstraction Contracts

Status: **Implemented** (Phase 02, work item CRA-29) in `src/contracts/models/`. Together they form the common inference boundary between model consumers and models. They are frozen dataclasses with string-valued enumerations and a `typing.Protocol`, and use only the Python standard library and the [structured values](#immutable-values) of the domain contracts. They import no provider SDK or legacy model module and run no inference. No provider, adapter, or gateway implements them yet.

Agents will depend on these contracts only. They never import a provider SDK.

| Contract | Module | Fields |
|---|---|---|
| `ModelReference` | `identity.py` | `provider_id`, `model_id`, `revision` |
| `ModelMessage` | `messages.py` | `role: MessageRole`, `content` |
| `InferenceParameters` | `parameters.py` | `temperature`, `top_p`, `top_k`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `max_output_tokens`, `seed`, `do_sample`, `stop_sequences`, `provider_options` |
| `ParameterOutcome` | `parameters.py` | `name`, `status: ParameterStatus`, `requested_value`, `effective_value`, `detail`, `provider_specific` |
| `ModelCapabilities` | `capabilities.py` | `input_modalities`, `output_modalities`, `message_roles`, `parameters`, `max_context_tokens`, `max_output_tokens`, `token_usage_reporting` |
| `ModalitySupport`, `RoleSupport`, `ParameterSupport` | `capabilities.py` | One declaration and its `SupportStatus` |
| `ModelRequest` | `requests.py` | `request_id`, `model`, `messages`, `parameters` |
| `ModelResponse` | `responses.py` | `request_id`, `requested_model`, `outcome`, `requested_parameters`, `effective_model`, `content`, `finish_reason`, `effective_parameters`, `parameter_outcomes`, `usage`, `failure` |
| `TokenMeasurement` | `usage.py` | `count`, `source`, `scope` |
| `DurationMeasurement` | `usage.py` | `seconds`, `source`, `scope` |
| `InferenceUsage` | `usage.py` | `input_tokens`, `output_tokens`, `total_tokens`, `duration` |
| `InferenceFailure` | `failures.py` | `category`, `description`, `unsupported_parameter`, `unsupported_capability`, `provider_error_code` |
| `ModelAssignment` | `assignments.py` | `consumer_id`, `model`, `parameters` |
| `ModelProvider`, `CapabilityLookupError` | `provider.py` | Provider protocol and capability lookup failure |

| Enumeration | Members |
|---|---|
| `MessageRole` | `SYSTEM`, `USER`, `ASSISTANT` |
| `Modality` | `TEXT`, `IMAGE`, `AUDIO`, `VIDEO`, `DOCUMENT` |
| `SupportStatus` | `SUPPORTED`, `UNSUPPORTED`, `UNKNOWN` |
| `ParameterStatus` | `APPLIED`, `ADJUSTED`, `UNSUPPORTED`, `UNCONFIRMED`, `NOT_APPLICABLE` |
| `InferenceOutcome` | `SUCCESS`, `UNSUPPORTED`, `FAILED` |
| `FinishReason` | `STOP`, `LENGTH`, `CONTENT_FILTER`, `UNKNOWN` |
| `MeasurementSource` | `PROVIDER_REPORTED`, `LOCALLY_OBSERVED` |
| `MeasurementScope` | `PROVIDER_EXECUTION`, `END_TO_END_REQUEST`, `UNKNOWN` |
| `InferenceFailureCategory` | `UNSUPPORTED_CAPABILITY`, `UNSUPPORTED_PARAMETER`, `CONTEXT_LIMIT_EXCEEDED`, `MODEL_UNAVAILABLE`, `TIMEOUT`, `RESOURCE_EXHAUSTED`, `PROVIDER_ERROR`, `UNKNOWN` |

Structural validation follows the [domain conventions](#structural-validation). Booleans are never accepted as numbers or token counts. No constructor generates identifiers, seeds, timestamps, or inference settings.

### Provider Protocol

`ModelProvider` is synchronous and structurally typed; local and remote providers need no common base class.

```python
class ModelProvider(Protocol):
    def get_capabilities(self, model: ModelReference) -> ModelCapabilities: ...
    def generate(self, request: ModelRequest) -> ModelResponse: ...
```

- `generate` returns execution failures and incompatible conditions as a `ModelResponse` carrying an `InferenceFailure`. No retry or fallback is implied.
- `get_capabilities` leaves undeterminable capabilities undeclared, which reads as `UNKNOWN`. When the lookup itself cannot be carried out, it raises `CapabilityLookupError`, which carries an `InferenceFailure` and no provider exception object.

### Identity and Messages

`ModelReference` is used for both the requested and the effective model. Identifiers are open strings; nothing is resolved or inferred from them. An unknown revision is `None`, and a requested revision is not evidence of the effective one.

Messages are textual, ordered, and preserved exactly. No chat template, tokenization, concatenation, truncation, or role conversion is applied. They are inference input, not the conversation history. Audio, document, and multimodal processing are not represented.

### Requested and Effective Parameters

All common parameters are optional. `None` means not specified in a request, and not known as an effective value; it never means disabled, zero, or neutral. `temperature=0` does not imply `do_sample=False`. Only universal structural ranges are checked.

`provider_options` holds provider-specific extensions. Their names may not be common parameter names (ignoring case and `-` versus `_`), their values may not be `None`, and visibly credential-bearing entries are rejected. Provider-native synonyms of common parameters are not detected. The credential check is a structural heuristic, not a secret scanner.

Each `ParameterOutcome` follows these rules:

| Status | Requested value | Effective value |
|---|---|---|
| `APPLIED` | Optional (absent for a known provider default) | Required; equal to the requested value when both exist |
| `ADJUSTED` | Required | Required; different |
| `UNSUPPORTED` | Required | Absent |
| `UNCONFIRMED` | Optional | Absent; never filled from the request |
| `NOT_APPLICABLE` | Optional | Absent |

A `ModelResponse` keeps `requested_parameters`, `effective_parameters`, and `parameter_outcomes` consistent: values must agree, every known effective value has an outcome, outcome names are unique, and, when the response succeeded or has content, every requested parameter has an outcome. No parameter is adjusted by these contracts. Whether an adjusted or unconfirmed condition is admissible in an experiment is not decided here.

### Capabilities

Declarations describe technical functionality, not quality. Anything undeclared is `UNKNOWN`, which differs from `UNSUPPORTED`. Seed support is the `seed` parameter declaration. Token limits are positive when known. Modalities other than text may be declared although requests are textual. No capability is discovered or interrogated.

### Responses and Original Content

- `content` is the generated text exactly as received. `None` (no output) differs from an empty string. No stripping, marker removal, translation, or report cleanup is applied.
- The execution outcome and the finish reason are independent. `SUCCESS` may end with `LENGTH` or `CONTENT_FILTER`.
- `SUCCESS` requires content and a finish reason, and permits neither a failure nor an unsupported parameter.
- `UNSUPPORTED` requires an unsupported-parameter or unsupported-capability failure. `FAILED` requires a failure of any other category.
- Partial content and measurements are kept for unsuccessful calls.
- `SUCCESS` means the inference executed. It says nothing about the correctness, completeness, or quality of a report.

### Usage Measurements

Each token count and the duration carry their own source and scope, so provider execution time is not confused with end-to-end request time. An unavailable measurement is `None`; zero is an observed value. Totals are not required to equal the sum of parts. Nothing is timed, tokenized, estimated, or costed, and equal token counts do not imply equal computational work across models.

### Failures

`InferenceFailure` is limited to the inference boundary; general execution errors are a [separate contract](#execution-trace-and-error-contracts). It holds a sanitized description and optional non-sensitive provider error code, never exception objects or raw provider responses. Unsupported-parameter and unsupported-capability failures name what is unsupported. Only visibly embedded credentials are rejected; sanitizing remains the caller's duty.

### Model Assignments

A `ModelAssignment` binds an extensible consumer identifier (an agent, an LLM-based orchestrator, a monolithic baseline) to a model and its conditions. Assignments sharing a model express single-model arrangements; different models express multi-model ones. Resolving a set of assignments belongs to configuration, which is not implemented.

### Interpretation Limits

The contracts do not assume that equal temperatures give equal output distributions, that equal seeds reproduce results across models, that equal token budgets mean equal computation, or that equal parameter names have equal provider semantics.

### Running the Model Contract Tests

The tests are in `tests/contracts/models/` and use synthetic data and test-only stand-ins. From the repository root:

```bash
python -m pytest tests/contracts/models
```

## Agent and Skill Contracts

Status: **Implemented** (Phase 02, work item CRA-30) in `src/contracts/agents/` and `src/contracts/skills/`. They are frozen dataclasses, string-valued enumerations, and `typing.Protocol` interfaces using only the Python standard library and the public contracts below. No agent, skill, registry, loader, or parser is implemented.

```text
agent contracts ──> skill contracts
       │
       ├──────────> model contracts ──> domain contracts
       └──────────> domain contracts
```

Skill contracts depend on no other contract package.

Agent definitions and skill instructions are declarative Markdown documents. Python represents and validates them structurally, and a later runtime will interpret different definitions through a common implementation. Specialization comes from responsibilities, context, instructions, and skills; there are no agent subclasses with built-in narrative instructions.

### Declarative Definition Formats

The convention for future definitions is:

```text
agents/
    introduction/
        AGENT.md
    development/
        AGENT.md
    conclusion/
        AGENT.md

skills/
    skill_identifier/
        SKILL.md
```

Neither directory exists yet. The examples below are illustrative and not operational. Parsing them and resolving the filesystem layout belong to later phases.

`AGENT.md` declares identity, version, responsibilities, section type, and base instructions. It never carries model selection, temperature, other inference parameters, or skill assignments.

```markdown
---
schema_version: 1
agent_id: example_agent
name: Example Agent
version: "1.0.0"
section_type: example_section

responsibilities:
  - Declared responsibility.
---

# Instructions

Declarative agent instruction content.
```

The front matter corresponds to `AgentDescriptor`; the instruction body is supplied as `AgentRequest.instructions`.

`SKILL.md` declares identity, version, description, responsibilities, input requirements, and reusable instructions. It never carries executable tools, credentials, provider selection, or overrides of experimental configuration.

```markdown
---
schema_version: 1
skill_id: example_skill
name: Example Skill
version: "1.0.0"
description: Illustrative skill descriptor.

responsibilities:
  - Declared responsibility.

inputs:
  - name: example_input
    kind: case_fact
    description: Declared input.
    required: true
---

# Instructions

Declarative instruction content.
```

The front matter and the instruction body together correspond to `SkillDefinition`.

### Skill Contracts

| Contract | Module | Fields |
|---|---|---|
| `SkillReference` | `identity.py` | `skill_id`, `version` |
| `SkillInputRequirement` | `inputs.py` | `name`, `kind: SkillInputKind`, `description`, `required` |
| `SkillDefinition` | `definition.py` | `reference`, `name`, `description`, `responsibilities`, `inputs`, `instructions` |
| `SkillRegistry`, `SkillLookupError` | `registry.py` | `resolve(reference) -> SkillDefinition` |

- A skill carries instructions only. It cannot execute code, access credentials, select providers, or modify experimental conditions.
- Assignment of skills to agents is independent of agent code. `AgentResult.used_skills` reports the identifier and version of each skill used; recording them in an execution record belongs to the trace contract.
- A reference names one declared version. Versions are opaque strings; no "latest" version is resolved.
- The input `name` means, by `kind`: for `CASE_FACT`, a case fact key; for `CONTEXT_FIELD`, one of `case_id`, `context_revision`, or `report_type`; for `PREVIOUS_SECTION`, the section type of an earlier section. These meanings are declarations; the contracts resolve no value and do not check availability.
- A required skill input is not a mandatory report field. Missing or contradictory information is never invented.
- Instructions are data, preserved exactly. Structural validation does not show that instruction content is safe.
- A registry returns exactly the requested version or raises `SkillLookupError`, which carries the reference. It never substitutes another skill or version.
- `SkillLookupError` represents a lookup failure before execution: an `AgentRequest` carries resolved definitions, so a skill that cannot be resolved never reaches an agent. The orchestration contracts represent it as a `SKILL_LOOKUP_FAILURE`; no orchestrator handles it yet.

### Agent Contracts

| Contract | Module | Fields |
|---|---|---|
| `AgentDescriptor` | `descriptor.py` | `agent_id`, `name`, `version`, `responsibilities`, `section_type` |
| `AgentContext` | `context.py` | `case_id`, `context_revision`, `report_type`, `facts`, `previous_sections` |
| `AgentRequest` | `requests.py` | `request_id`, `run_id`, `agent`, `context`, `model_assignment`, `skills`, `language`, `instructions` |
| `AgentResult` | `results.py` | `request_id`, `agent_id`, `agent_version`, `outcome`, `section`, `used_skills`, `inference_responses`, `failure` |
| `AgentFailure` | `failures.py` | `category`, `description`, `skill`, `missing_input`, `inference_failure`, `inference_request_id` |
| `validate_agent_result` | `consistency.py` | Request-to-result structural validation |
| `Agent` | `agent.py` | `execute(request) -> AgentResult` |

| Enumeration | Members |
|---|---|
| `SkillInputKind` | `CASE_FACT`, `CONTEXT_FIELD`, `PREVIOUS_SECTION` |
| `AgentOutcome` | `SUCCESS`, `PARTIAL`, `FAILED` |
| `AgentFailureCategory` | `INVALID_CONTEXT`, `SKILL_UNAVAILABLE`, `SKILL_INPUT_MISSING`, `MODEL_FAILURE`, `INVALID_OUTPUT`, `EXECUTION_FAILURE`, `UNKNOWN` |

`Agent` is one synchronous, structurally typed interface for every agent definition. An implementation obtains model access through the [model boundary](#model-abstraction-contracts) when constructed, not through the request. It selects no provider, invokes no other agent, and makes no orchestration decision.

### Context Assignment and Provenance

`AgentContext` holds only the assigned facts and earlier sections. It reuses `CaseFact`, with its observations, information status, and provenance, and `ReportSection`. It contains no complete `CaseContext`, input artifact, audio, or document, and nothing is selected or retrieved by the contract.

Earlier sections are generated narrative, not verified evidence, and are kept apart from facts. Their text can expose information beyond the assigned facts. Orchestration will have to account for this when controlling context distribution in experiments.

### Model and Skill Assignment

An `AgentRequest` carries a `ModelAssignment` whose `consumer_id` equals the agent identifier, and an ordered tuple of skill definitions with at most one version per skill. Base instructions are separate from skills. Nothing is selected, added, or changed by the contract.

**Skill ablation:** `skills=()` disables skills. The same descriptor, instructions, context, model, and parameters can be given with zero, one, or several skills. There is no `enabled` flag and no default skill.

### Results and Failures

| Outcome | Successful inference response | Section with non-blank narrative | Agent failure |
|---|---|---|---|
| `SUCCESS` | Required | Required | Not allowed |
| `PARTIAL` | Required | Required | Required, explaining what is incomplete |
| `FAILED` | Not required | Not allowed | Required |

- `SUCCESS` cannot list an unsuccessful inference, or one that ended with `LENGTH` or `CONTENT_FILTER`. A later successful inference does not remove that restriction.
- `PARTIAL` and `FAILED` keep every available response, successful or not. `FAILED` may have none when execution fails before inference.
- A finish reason of `UNKNOWN` is accepted in `SUCCESS` and stays `UNKNOWN`. It does not confirm normal completion, so experimental analysis must distinguish `STOP` from an unavailable finish reason.
- A successful inference is necessary for a usable section. It does not show factual correctness or report quality.
- Model responses are preserved as received; their metrics and effective parameters are not duplicated.
- `SUCCESS` is structural. It does not establish factual accuracy, legal correctness, or report quality.

`AgentFailure` names the skill for `SKILL_UNAVAILABLE` and `SKILL_INPUT_MISSING`, the input for `SKILL_INPUT_MISSING`, and carries the model contracts' `InferenceFailure` for `MODEL_FAILURE`. A capability lookup failure has no inference request identifier. No exception object or raw provider payload is kept, and no retry, recovery, or fallback is implied.

### Request-to-Result Validation

`validate_agent_result(request, result)` raises `ValueError` unless:

- Request identifier, agent identifier, and agent version match.
- A section has the agent's section type and cites only assigned facts.
- Used skills are assigned versions in assignment order; `SUCCESS` reports all of them.
- Every inference response records the assigned requested model and parameters, with booleans distinct from numbers.
- A skill named by a failure (`SKILL_UNAVAILABLE` or `SKILL_INPUT_MISSING`) is an assigned skill with the exact assigned version. With no assigned skills, no skill failure is valid.
- A missing input is a required input of that skill.
- A model failure that names an inference matches a preserved, unsuccessful response.

Differences between requested and effective conditions are not rejected. The check compares declared information only: it does not prove that a skill was applied, that every inference was reported, or that the narrative is faithful to its sources. It is not evaluation.

### Running the Agent and Skill Contract Tests

The tests use synthetic data and test-only implementations. From the repository root:

```bash
python -m pytest tests/contracts/agents tests/contracts/skills
```

## Orchestration Contracts

Status: **Implemented** (Phase 02, work item CRA-31) in `src/contracts/orchestration/`. They are frozen dataclasses, string-valued enumerations, and `typing.Protocol` interfaces using only the Python standard library and the public domain, model, agent, and skill contracts. No existing contract package depends on them. No orchestrator, strategy, scheduler, or state machine is implemented, no coordination prompt is built, and no model is called. Neither strategy has been executed, and no experimental result has been produced.

```text
orchestration contracts ──┬──> agent contracts
                          ├──> skill contracts
                          ├──> model contracts
                          └──> domain contracts
```

| Contract | Module | Fields |
|---|---|---|
| `OrchestrationDescriptor` | `descriptor.py` | `orchestrator_id`, `version`, `strategy: OrchestrationStrategy`, `model_assignment` |
| `AgentAssignment` | `assignments.py` | `agent: AgentDescriptor`, `model_assignment: ModelAssignment`, `skills`, `instructions` |
| `AgentContextConstraint` | `policies.py` | `agent_id`, `fact_ids`, `fact_projection: FactProjection`, `previous_section_sources` |
| `ContextDistributionPolicy` | `policies.py` | `constraints` |
| `AgentDependency` | `policies.py` | `agent_id`, `predecessor_id`, `condition: DependencyCondition` |
| `OrderingConstraint` | `policies.py` | `before_agent_id`, `after_agent_id` |
| `OrchestrationPolicy` | `policies.py` | `max_agent_executions`, `max_coordination_inferences`, `clarification_policy`, `failure_policy`, `dependencies`, `ordering_constraints` |
| `OrchestrationStep` | `planning.py` | `step_id`, `agent_id`, `fact_ids`, `previous_section_ids` |
| `OrchestrationPlan` | `planning.py` | `steps` |
| `OrchestrationRequest` | `requests.py` | `run_id`, `orchestrator`, `case_context`, `conversation_state`, `agent_assignments`, `context_policy`, `execution_policy`, `initial_plan`, `required_section_types`, `language` |
| `AgentExecutionRecord` | `executions.py` | `step_id`, `request: AgentRequest`, `result: AgentResult` |
| `OrchestrationDecision` | `decisions.py` | `decision_id`, `decision_type: DecisionType`, `step`, `clarification_request_ids`, `inference_request_id`, `reason` |
| `OrchestrationFailure` | `failures.py` | `category`, `description`, `step_id`, `agent_id`, `agent_request_id`, `decision_id`, `inference_request_id`, `skill`, `agent_failure`, `inference_failure` |
| `OrchestrationResult` | `results.py` | `run_id`, `orchestrator_id`, `orchestrator_version`, `outcome`, `decisions`, `agent_executions`, `coordination_responses`, `clarification_requests`, `failures` |
| `OrchestrationEvent` | `trace.py` | `event_id`, `run_id`, `category`, `decision`, `execution`, `clarification_requests`, `failure`, `outcome` |
| `OrchestrationTraceSink` | `trace.py` | `emit(event) -> None` |
| `validate_orchestration_result` | `consistency.py` | Request-to-result structural validation |
| `Orchestrator` | `orchestrator.py` | `execute(request) -> OrchestrationResult` |

| Enumeration | Members |
|---|---|
| `OrchestrationStrategy` | `DETERMINISTIC`, `LLM_BASED` |
| `FactProjection` | `FIXED`, `SUBSET` |
| `DependencyCondition` | `EXECUTED`, `SUCCEEDED` |
| `ClarificationPolicy` | `WAIT_FOR_CLARIFICATION`, `PROCEED_WITH_UNRESOLVED_FACTS` |
| `FailurePropagationPolicy` | `FAIL_FAST`, `CONTINUE_INDEPENDENT` |
| `DecisionType` | `EXECUTE_AGENT`, `REQUEST_CLARIFICATION`, `STOP` |
| `OrchestrationFailureCategory` | `AGENT_FAILURE`, `SKILL_LOOKUP_FAILURE`, `MODEL_FAILURE`, `INVALID_DECISION`, `BUDGET_EXCEEDED`, `EXECUTION_FAILURE`, `UNKNOWN` |
| `OrchestrationOutcome` | `SUCCESS`, `PARTIAL`, `FAILED`, `CLARIFICATION_REQUIRED` |
| `OrchestrationEventCategory` | `DECISION`, `AGENT_EXECUTION`, `CLARIFICATION_REQUIRED`, `FAILURE`, `COMPLETION` |

Structural validation follows the [domain conventions](#structural-validation). Budgets are strict integers; booleans are rejected. No constructor generates identifiers, timestamps, versions, or experimental defaults.

### Strategy-Neutral Interface

`Orchestrator` is one synchronous, structurally typed interface. Deterministic and LLM-based strategies use the same `OrchestrationRequest` and `OrchestrationResult`, no inheritance is required, and neither strategy is mandatory or permanent. An implementation receives model access and a trace sink when constructed, not through the request.

`OrchestrationDescriptor` identifies the strategy and its authorized inference conditions:

- `DETERMINISTIC` carries no coordination model assignment and requires `max_coordination_inferences == 0`.
- `LLM_BASED` requires a coordination `ModelAssignment` whose `consumer_id` equals `orchestrator_id`, and a positive coordination budget.
- No provider is selected and no model is discovered or assigned automatically.

### Coordination and Experimental Authority

The request carries every experimental condition explicitly; there is no hidden configuration, shared mutable state, registry, filesystem, or environment access. An orchestrator may select authorized agents, order them within the policies, and distribute authorized context. It may not introduce agents, replace models or parameters, change skills or their order, modify instructions, widen context, override budgets, or read evaluation results or research profiles. Validation checks declared compliance only; runtime enforcement belongs to the future orchestrator. See [orchestration.md](orchestration.md#coordination-and-experimental-authority).

### Agent Assignments

`AgentAssignment` names an available agent and its authorized conditions, not an executed request. The model assignment's `consumer_id` equals the agent identifier. Skills keep their identities, versions, definitions, and order; one version per skill, and `skills=()` is allowed. Base instructions are non-blank and preserved exactly. Assignments sharing a model express single-model configurations; different models express multi-model ones.

An `OrchestrationRequest` requires at least one assignment, unique agent identifiers, and an `orchestrator_id` distinct from every agent identifier. Every required section type, non-empty and unique, must be the section type of an authorized agent.

### Plans and Decisions

An `OrchestrationStep` states exactly what one execution receives: an agent, ordered fact identifiers, and ordered previous section identifiers. An `OrchestrationPlan` is a non-empty ordered sequence with unique step and agent identifiers. A request may carry a fixed plan; it must conform to the assignments, context constraints, dependencies, ordering constraints, and execution limit. Before execution begins, the section types of its planned agents, taken from their authorized `AgentDescriptor`, must together cover every required section type; otherwise the request is rejected with the missing types. Agents producing only optional sections may be omitted or included, and any authorized agent producing a required section type may provide it. Nothing adds steps or changes the required section types.

A fixed plan is binding. The executed steps must be a prefix of the plan, unchanged and in order. A step that cannot execute because a dependency or another constraint is unsatisfied stops execution; it is never skipped, under either failure propagation policy. A valid plan interrupted in this way yields `PARTIAL` or `FAILED` with its completed executions and failures. Such an execution failure is distinct from an invalid configuration, which is rejected when the request is constructed.

A strategy may also operate without a plan (`initial_plan=None`) by recording incremental decisions. Dynamic coordination may select other authorized agents that the policies permit; it may still fail to produce every required section, and only `SUCCESS` requires them all. Nothing generates or revises plans.

`OrchestrationDecision` records each observable coordination decision in chronological order:

| Type | Step | Clarification request identifiers |
|---|---|---|
| `EXECUTE_AGENT` | Required | Not allowed |
| `REQUEST_CLARIFICATION` | Not allowed | At least one existing, outstanding open request |
| `STOP` | Not allowed | Not allowed |

`inference_request_id` names the coordination response a decision rests on; several decisions may share one. It never names an agent inference. `reason` is an optional concise operational note; private model chain-of-thought is neither requested nor stored. Rejected model proposals stay visible as a preserved `ModelResponse` and an `INVALID_DECISION` failure, never as an authorized step. Nothing parses or executes decisions.

### Context Distribution and Provenance

`ContextDistributionPolicy` holds exactly one `AgentContextConstraint` per authorized agent. Fact distribution is separate from access to earlier sections:

| Distribution | Representation |
|---|---|
| Full | Every case fact authorized, `FIXED` |
| Selective | A selection authorized, `FIXED` (exactly that selection) or `SUBSET` (any subset in the authorized order) |
| Sequential | Authorized facts plus `previous_section_sources`: agents whose earlier sections may be supplied |

An empty `previous_section_sources` means that no earlier section may be supplied; an agent is never its own source. Every authorized fact belongs to the `CaseContext`, and every source is an authorized agent.

Validation of each execution requires the original case identity, context revision, and report type, and compares every assigned `CaseFact` with the original in full: key, status, observations, evidence status, provenance, and structured values, with booleans kept distinct from numbers at any depth. Matching identifiers alone are insufficient. Every previous section must be identical in content to a section produced by an earlier execution of an authorized source; self, future, unknown, and modified references are rejected. No raw audio, document, or `InputArtifact` collection reaches an agent.

Earlier sections are generated narrative, not verified source information. They can reveal information beyond an agent's assigned facts, which context distribution experiments must account for. Nothing selects facts semantically, projects context, or builds prompts.

### Clarification Boundaries

The domain `CaseContext`, `ConversationState`, and `ClarificationRequest` are reused. A supplied conversation state must belong to the same case and context revision, and its clarification fact and artifact references must resolve in the `CaseContext`. A request without a conversation state is explicitly non-interactive; no clarification history is inferred from its absence.

- `WAIT_FOR_CLARIFICATION`: open requests block generation. The result is `CLARIFICATION_REQUIRED` with exactly those open requests, no agent execution, and no failure. No coordination inference is required.
- `PROCEED_WITH_UNRESOLVED_FACTS`: generation may proceed. Unresolved facts reach agents unchanged, and the open requests remain visible in the result. `CLARIFICATION_REQUIRED` is not a valid outcome under this policy.

In every outcome `clarification_requests` equals the open requests of the supplied state, unchanged. No answer is fabricated, no request is closed or created, and no conversation stage changes. An orchestration result does not establish that the conversation is completed. Answers and clarification limits are represented by the [conversation contracts](#input-and-conversation-contracts); question generation and stage transitions belong to the conversational component of later phases.

### Execution Policies and Dependencies

`OrchestrationPolicy` states:

- `max_agent_executions`: positive; counts agent executions, each agent at most once. It is neither an inference-call nor a token budget, because one execution may involve several inference responses.
- `max_coordination_inferences`: non-negative; counts coordination model responses, successful or not, separately from agent inference responses.
- `dependencies`: `EXECUTED` requires the predecessor to have executed earlier with any outcome. It establishes execution only, not success, a usable or complete section, or factual correctness. `SUCCEEDED` requires an earlier `SUCCESS`, so `PARTIAL` and `FAILED` do not satisfy it.
- `ordering_constraints`: when both agents execute, the first executes earlier. Neither is required to execute.

Self-dependencies, duplicates, and cycles through dependencies and orderings are rejected; the request rejects unknown agents. There is no implicit unlimited value, no retry, and no recovery. Matched budgets and aggregate token limits are declared by the [configuration contracts](#configuration-and-experiment-contracts); experiment configuration resolution belongs to later work. Nothing enforces budgets at run time, schedules, or estimates cost.

### Failure Propagation

| Policy | After a `PARTIAL` or `FAILED` agent result |
|---|---|
| `FAIL_FAST` | No further agent execution. |
| `CONTINUE_INDEPENDENT` | Other authorized agents may execute only while their declared dependencies remain satisfied. |

`FAIL_FAST` takes precedence over dependency satisfaction: an `EXECUTED` dependency does not permit continuation after a `PARTIAL` or `FAILED` result. Under `CONTINUE_INDEPENDENT`, an agent with an `EXECUTED` dependency may follow a failed predecessor when every other constraint holds; a `SUCCEEDED` dependency remains unsatisfied. `CONTINUE_INDEPENDENT` never permits skipping a step of a fixed plan.

Under both policies no agent runs without its required predecessor, no missing section is substituted, partial sections never count as successful predecessors, no failed agent is repeated, and no assignment changes. A continuation policy is not a retry or correction policy.

`OrchestrationFailure` reuses `AgentFailure` and `InferenceFailure` and keeps them unchanged. Each reference has one explicit scope:

| Reference | Must resolve to |
|---|---|
| `step_id` | A step of a recorded decision or of the fixed plan |
| `agent_id` | An authorized agent, consistent with the step and agent request |
| `agent_request_id` | The `AgentRequest` of a recorded execution |
| `decision_id` | A recorded decision |
| `inference_request_id` | A preserved coordination response, never an agent inference |

| Category | Requirements |
|---|---|
| `AGENT_FAILURE` | `agent_request_id` and `agent_failure`, equal to the failure of that agent result. Every agent failure is represented exactly once. |
| `SKILL_LOOKUP_FAILURE` | `agent_id` and `skill`, an exact assigned skill version; no agent request, since an unresolved skill never reaches an agent. |
| `MODEL_FAILURE` | `inference_failure`. With `inference_request_id`, the coordination response is unsuccessful and carries the same failure; without one (for example a capability lookup), no response exists. |
| Other categories | Optional references; they may name successful coordination responses. |

Genuine pre-execution failures need no evidence that does not exist. No exception object, raw provider payload, or operational secret is kept; descriptions visibly embedding credentials are rejected. This is not a cross-component error framework; the common form is [`ExecutionError`](#structured-errors), which can keep this failure unchanged.

### Results and Outcomes

`AgentExecutionRecord` pairs a complete `AgentRequest` with its `AgentResult` and applies `validate_agent_result`. Model responses, metrics, and effective conditions stay in the agent result and are not duplicated.

`OrchestrationResult` derives usable sections from `SUCCESS` and `PARTIAL` agent results in execution order (`sections`); narrative is not stored a second time. No `ReportDocument` is built, and execution order is not report presentation order.

| Outcome | Requirements |
|---|---|
| `SUCCESS` | At least one execution, all `SUCCESS`; every required section type produced; a fixed plan completed; no failure; no unsuccessful coordination response; coordination evidence for every executed LLM-based decision. |
| `PARTIAL` | At least one usable section and at least one failure. Completed and incomplete usable sections and all failures are kept. |
| `FAILED` | No usable section and at least one failure. Inference evidence may be kept. |
| `CLARIFICATION_REQUIRED` | At least one open request; no execution, execution decision, or failure. |

Across the run, decision, step, agent, agent request, section, and clarification request identifiers are unique, and inference request identifiers are unique across coordination and agent responses. Every execution corresponds to an `EXECUTE_AGENT` decision with the same step, in decision order. An execution decision without an execution must be explained by a failure naming its step or decision.

### Coordination Inference Attribution

Coordination responses are kept in `coordination_responses`, separate from agent inference responses inside agent results. Deterministic results have no coordination evidence. For LLM-based results, every executed decision names a preserved successful coordination response, every response records the assigned coordination model and requested parameters, and unsuccessful responses count toward the coordination budget. Differences between requested and effective conditions are not rejected; they stay visible for later compatibility decisions.

### Trace Emission

`OrchestrationTraceSink.emit(event)` is a one-way interface: it returns nothing and offers no read-back or evaluation feedback. `OrchestrationEvent` carries a caller-supplied identifier, the run identifier, a category, and exactly the typed information of that category: a decision, an execution record of the same run, open clarification requests, a failure, or the final outcome. No timestamp, measurement, or arbitrary payload is generated. Nothing persists, logs, or stores events, and no operational emitter exists. The complete record of a run and the cross-component error representation are the separate [execution trace and error contracts](#execution-trace-and-error-contracts); orchestration does not depend on them.

### Request-to-Result Validation

`validate_orchestration_result(request, result)` raises `ValueError` unless:

- Run identity, orchestrator identity and version, and strategy conditions match.
- Every execution uses an authorized agent with the exact assigned descriptor, model assignment and requested parameters, skills in order, base instructions, output language, and run identity.
- Context integrity holds as described above, and fact selections satisfy the context policy.
- The fixed plan, dependencies, ordering constraints, failure propagation policy, and execution and coordination budgets are respected.
- Failure references resolve to actual evidence within their scopes.
- Outcome, clarification, and required section rules hold.

Comparisons keep booleans distinct from numbers at any depth. Passing does not show that every call was recorded, that coordination decisions were semantically appropriate, or that narrative is faithful to its sources. It is not evaluation and corrects nothing.

### Running the Orchestration Contract Tests

The tests use synthetic data and test-only stand-ins; their inference responses are synthetic fixtures, not model executions. From the repository root:

```bash
python -m pytest tests/contracts/orchestration
```

## Input and Conversation Contracts

Status: **Implemented** (Phase 02, work item CRA-32) in `src/contracts/inputs/` and `src/contracts/conversation/`. They are frozen dataclasses, string-valued enumerations, and `typing.Protocol` interfaces using only the Python standard library, the public domain contracts, and, for conversation, the public input contracts. No input processor or conversation handler exists. Nothing reads, transcribes, extracts, translates, or detects the language of any content.

```text
conversation contracts ──> input contracts ──> domain contracts
          └──────────────────────────────────> domain contracts
```

The domain `InputArtifact`, `InputKind`, `FactObservation`, `CaseFact`, `CaseContext`, `InformationStatus`, `EvidenceStatus`, `ConversationState`, `ConversationStage`, `ClarificationRequest`, `ClarificationStatus`, and `FrozenMap` are reused unchanged.

### Input Contracts

| Contract | Module | Fields |
|---|---|---|
| `LanguagePolicy` | `languages.py` | `accepted_input_languages`, `conversation_language`, `report_language` |
| `CandidateObservation` | `observations.py` | `key`, `observation: FactObservation` |
| `InputProcessingRequest` | `requests.py` | `request_id`, `case_id`, `artifact`, `language_policy` |
| `InputProcessingFailure` | `failures.py` | `category`, `description` |
| `InputProcessingResult` | `results.py` | `request_id`, `outcome`, `derived_artifacts`, `candidate_observations`, `failure` |
| `validate_input_processing_result` | `consistency.py` | Request-to-result structural validation |
| `InputProcessor` | `processor.py` | `process(request) -> InputProcessingResult` |

| Enumeration | Members |
|---|---|
| `InputProcessingOutcome` | `SUCCESS`, `PARTIAL`, `FAILED` |
| `InputProcessingFailureCategory` | `INVALID_INPUT`, `UNSUPPORTED_INPUT`, `PROCESSING_FAILURE`, `UNKNOWN` |

**Artifacts and provenance.** All four input kinds are `InputArtifact`: text keeps its verbatim content, forms keep immutable structured content, and audio and document artifacts keep only an external reference. A processing request carries one original artifact (no `derived_from`). A transcript, extracted text, translation, or normalized form is a new artifact with its own identifier that names its sources, so the original is never replaced. `validate_input_processing_result` requires matching request identifiers, no reuse of the original identifier, derivation sources limited to the request artifact and the result's own derivatives, no cycle, and candidate observations that cite one of these artifacts.

**Candidate observations** are proposed information, not accepted or verified case information. Their evidence status is `REPORTED` or `UNVERIFIED`; `VERIFIED` is rejected because extraction is not independent verification. Several candidates may share a key, and contradictory ones are kept side by side. Observation identifiers are unique within a result. Nothing creates a `CaseFact`, selects a value, resolves a conflict, scores confidence, or changes a `CaseContext`.

| Outcome | Derivatives and candidates | Failure |
|---|---|---|
| `SUCCESS` | Any number, including none | Not allowed |
| `PARTIAL` | At least one | Required |
| `FAILED` | None | Required |

### Language Policy

The three dimensions are configured explicitly. Accepted input languages are non-empty and unique; the conversation and report languages are independent of them and of each other. Identifiers are compared exactly as written, without a language taxonomy or normalization. An original artifact whose declared language is not accepted is rejected by the processing request, the conversation request, and the conversation snapshot. An unknown language stays unknown. Derived artifacts are not restricted, and never replace their originals.

### Conversation Contracts

| Contract | Module | Fields |
|---|---|---|
| `ConversationMessage` | `messages.py` | `message_id`, `role: ConversationRole`, `content`, `artifact_ids`, `clarification_request_ids` |
| `ConversationHistory` | `history.py` | `conversation_id`, `case_id`, `messages` |
| `ClarificationLimits` | `clarification.py` | `max_questions` |
| `ClarificationProgress` | `clarification.py` | `limits`, `questions_asked`, `termination_reason`; derived `remaining_questions` |
| `ConversationSnapshot` | `snapshot.py` | `history`, `state`, `case_context`, `language_policy`, `clarification_progress` |
| `ConversationRequest` | `requests.py` | `request_id`, `current_snapshot`, `new_messages`, `new_artifacts` |
| `ConversationFailure` | `failures.py` | `category`, `description`, `input_failure` |
| `ConversationResult` | `results.py` | `request_id`, `outcome`, `snapshot`, `failure` |
| `validate_conversation_progression`, `validate_conversation_result` | `consistency.py` | Snapshot-to-snapshot and request-to-result structural validation |
| `ConversationHandler` | `handler.py` | `handle(request) -> ConversationResult` |

| Enumeration | Members |
|---|---|
| `ConversationRole` | `USER`, `ASSISTANT`, `SYSTEM` |
| `ClarificationTerminationReason` | `NO_CLARIFICATION_NEEDED`, `INFORMATION_RESOLVED`, `USER_UNABLE_TO_PROVIDE`, `LIMIT_REACHED`, `CLARIFICATION_DISABLED`, `CANCELLED` |
| `ConversationOutcome` | `AWAITING_INPUT`, `CLARIFICATION_REQUIRED`, `READY_FOR_GENERATION`, `FAILED`, `CANCELLED` |
| `ConversationFailureCategory` | `INVALID_INPUT`, `INPUT_PROCESSING_FAILURE`, `HANDLING_FAILURE`, `UNKNOWN` |

### Messages and History

Messages describe the user-facing exchange and are not model inference messages. A user message references one or more original artifacts and has no text of its own, so supplied content exists in one place; it may name the clarification requests it answers. An assistant message has non-blank text and may name the requests it communicates. A system message is a notification without references. History keeps the supplied order, may be empty, and is never sorted, summarized, truncated, or rewritten.

### Conversation Snapshot

A snapshot relates history, state, case context, language policy, and clarification progress, which stay separate concepts. It requires one case and one conversation identity, matching context revisions, and resolvable artifact, fact, and request references. User messages cite original, collected artifacts. A user message answers only requests communicated earlier, and response attribution agrees in both directions: each answered request records a response that is, or derives from, an artifact of that message, and every recorded response is, or derives only from, artifacts supplied in answer to that request. Closed requests stay represented. Assistant and system text is never user evidence.

### Progressive Snapshots

A conversation evolves as a series of immutable snapshots. `validate_conversation_progression(previous, current)` compares two supplied snapshots and produces nothing. Identity, report type, language policy, and question limit are unchanged; a terminal stage (`COMPLETED`, `FAILED`, or `CANCELLED`) never changes in later snapshots; earlier messages remain an unchanged prefix; artifacts, collected references, fact identifiers and keys, observations, clarification requests with their questions and targets, and recorded responses are all kept. The context revision never moves backward and must increase when artifacts or facts change; a change to the conversation alone needs no new revision. "Unchanged" means equal content and equal types, so `True`, `1`, and `1.0` differ at any depth. A fact's status may change when observations are added, under the [domain rules](#information-status) for selection and resolution.

### Bounded Clarification and Termination

`max_questions` is explicit; `0` disables clarification, and there is no default or unlimited value. Each request referenced by an assistant message consumes one unit, including a repeated question. Creating a request without communicating it, receiving an answer, a new context revision, and a new request identifier neither consume nor restore units. `questions_asked` must equal the references recorded in the history, and nothing is inferred from message text. An exhausted budget does not prevent answers to questions already asked.

Termination is declared, never inferred. `LIMIT_REACHED` requires an exhausted positive budget, `CLARIFICATION_DISABLED` a budget of zero, and a terminated process has no open request, keeps its reason, and asks nothing further. An exhausted budget, a terminated clarification process, a closed request, and a finished conversation are four different things. Ending clarification supplies no information: unknown, contradictory, and pending facts stay as they are, and no fact must become supplied.

A request for missing information targets an existing `CaseFact`, which may state that the information has not been supplied. No report field is mandatory, and no fact is fabricated for completeness.

### Conversation Requests and Results

A request carries the current snapshot and the newly supplied user messages and original artifacts, which may both be empty. New messages reference only the new artifacts, new identifiers collide with nothing in the snapshot, and answered requests were already communicated.

| Outcome | Requirements |
|---|---|
| `AWAITING_INPUT` | Non-terminal stage; no failure |
| `CLARIFICATION_REQUIRED` | Non-terminal stage; clarification not terminated; an open request already communicated or still within budget; no failure |
| `READY_FOR_GENERATION` | Non-terminal stage; no failure; open requests may remain |
| `FAILED` | A structured failure; required when the stage is `FAILED` |
| `CANCELLED` | Exactly when the stage is `CANCELLED`; no failure |

`validate_conversation_result(request, result)` requires matching identifiers and a valid progression. Unless the result is `FAILED`, submitted messages are appended in order before any response and submitted artifacts are collected. A failed result may leave input unaccepted; the request then remains the record of the submission. No result replaces submitted input or adds user messages or original artifacts that were not supplied.

### Handoff to Generation

The [orchestration request](#orchestration-contracts) is unchanged. Its `case_context` and `conversation_state` come from the snapshot's case context and state, and its `language` from `language_policy.report_language`. History and clarification accounting do not reach `AgentContext`. `READY_FOR_GENERATION` means a handoff is structurally available; it claims neither completeness nor correctness and does not override `WAIT_FOR_CLARIFICATION`.

### Experimental Use

The same consolidated `CaseContext` can be given to different generation conditions, which isolates generation. Original inputs, derivatives, candidates, and snapshots can also record the stages before generation, so that their effects can be considered separately. Neither experimental design is implemented.

### Limitations

Validation is structural. It does not show that an extraction, transcript, or translation is accurate, that information was needed, that a declared termination reason is truthful, or that a handler recorded everything that happened. Apart from keeping terminal stages, stage changes between snapshots are not constrained: progression validation is not a conversation state machine. Descriptions of failures reject only visibly embedded credentials.

### Running the Input and Conversation Contract Tests

The tests use synthetic data and test-only stand-ins. From the repository root:

```bash
python -m pytest tests/contracts/inputs tests/contracts/conversation
```

## Configuration and Experiment Contracts

Status: **Implemented** (Phase 02, work item CRA-33) in `src/contracts/configuration/` and `src/contracts/experiments/`. They are frozen dataclasses and string-valued enumerations that use the standard library and the public contracts above. They load no file, resolve no reference, select nothing, and run nothing. Research profiles are not an input to either package. Experiment contracts depend on configuration contracts, never the reverse.

### Configuration Contracts

| Contract | Fields | Purpose |
|---|---|---|
| `ModelCatalogEntry`, `ModelCatalog` | alias, model, enabled; catalog identifier, version, entries | Declared models |
| `ArchitectureConfiguration` | identifier, version, variant, required section types, generation, agent identifiers, agent assignments, skill mode, orchestrator, execution policy, context | One architecture variant and its consumers |
| `MonolithicGeneration` | generator identifier, model assignment, instructions | The single baseline generation |
| `ContextRule`, `ContextConfiguration` | consumer, fact access, fact keys, fact projection, previous-section sources | Reusable context distribution |
| `ResourceLimits`, `BudgetConfiguration` | three aggregate limits; identifier, version, mode, matched dimensions, limits, accounting scope | [Computational budgets](computational-budgets.md) |
| `CompatibilityPolicy` | unsupported parameters, silent adjustments, model overrides | Parameter override policy |
| `ConversationConditions` | language policy, interactive, clarification limits, clarification policy | Conversation conditions |

Enumerations: `ConfigurationStatus`, `ArchitectureVariant`, `SkillMode`, `FactAccess`, `BudgetComparisonMode`, `ResourceDimension`, and `UnsupportedParameterAction`. Variant rules are described in [architecture-variants.md](architecture-variants.md).

| Check | What it verifies |
|---|---|
| `validate_model_assignments` | Unique consumers; every model declared and enabled |
| `validate_skill_definitions` | One skill version has one definition |
| `validate_equivalent_budgets` | Matched dimensions, limits, and scope agree |
| `validate_context_policy` | A supplied case policy matches the declaration |

### Experiment Contracts

| Contract | Fields | Purpose |
|---|---|---|
| `ExperimentDefinition` | identifier, version, name, status, model catalog, conditions, comparisons | One versioned experiment |
| `ExperimentCondition` | identifier, status, architecture, budget, conversation, dataset, repetition, compatibility, parameter selection | One condition |
| `ComparisonDeclaration` | identifier, condition identifiers, varied factors, budget mode | What is compared and what varies |
| `RepetitionPolicy` | seeds, repetitions per seed, seed application | Experiment-level seeds |
| `SyntheticDatasetReference` | dataset identifier, version, split, synthetic | Reference to synthetic data |
| `ParameterSelection` | authorization reference, selection dataset, trials per model, equal search budget, freeze, search method, objective metric | Declared selection procedure |

Enumerations: `DatasetSplit`, `SeedApplication`, and `ExperimentalFactor`. `differing_factors` lists the factors that differ between conditions; `validate_comparison` checks a declaration against them.

### Completeness

Contradictory declarations are rejected in every state. Open decisions are allowed only in a `DRAFT`, and `unresolved()` lists them. A `READY` condition has:

- A complete architecture: required structure, every consumer's model and instructions, skill mode, context rules, and, for multi-agent variants, orchestrator and execution policy.
- A budget with its matched dimensions and limits, conversation conditions, a synthetic dataset reference, seeds and repetitions, and a compatibility policy.
- A parameter selection record, with its search method and objective metric identifiers, when model overrides are permitted.
- For multi-agent variants, enough [revision information](architecture-variants.md#model-identity) to show the classification.
- `max_output_tokens` for every model consumer. Other inference parameters may stay unspecified; unspecified is not neutral.

A `READY` experiment also has a model catalog, at least one condition, and only ready conditions.

**Readiness is structural.** It does not establish that a model, provider, or dataset is available, that parameters are supported, that a run is feasible, or that budgets will be respected.

### Identity and Immutability

Experiments, catalogs, architectures, and budgets carry explicit identifiers and versions. A condition is identified by its experiment identifier, experiment version, and condition identifier. Within an experiment, one configuration identifier and version stands for one content; across experiments nothing checks this. Objects are frozen and collections are tuples. All values are requested conditions; effective conditions are reported by the [model abstraction](#model-abstraction-contracts).

Credentials have no field. Instruction text and experiment identifiers are checked with the same bounded heuristic as other contracts, which is not a secret scanner.

### Running the Configuration and Experiment Contract Tests

```bash
python -m pytest tests/contracts/configuration tests/contracts/experiments
```

## Execution Trace and Error Contracts

Status: **Implemented** (Phase 02, work item CRA-34) in `src/contracts/errors/` and `src/contracts/trace/`. They are frozen dataclasses and string-valued enumerations that use the standard library and the public contracts above. No other package depends on them. They are data and structural validation only: nothing collects, times, counts, emits, serializes, or stores anything.

### Structured Errors

| Contract | Fields or purpose |
|---|---|
| `ExecutionError` | `error_id`, `run_id`, `origin`, `code`, `description`, `operation_kind`, `operation_id`, `component_failure`, `skill`, `cause_ids` |
| `ErrorOrigin` | `CONFIGURATION`, `INPUT_PROCESSING`, `CONVERSATION`, `MODEL_INFERENCE`, `SKILL_RESOLUTION`, `AGENT_EXECUTION`, `ORCHESTRATION`, `REPORT_ASSEMBLY`, `DOCUMENT_EXPORT`, `EXPERIMENT_EXECUTION`, `TRACE_HANDLING`, `UNKNOWN` |
| `OperationKind` | `INFERENCE`, `AGENT_EXECUTION`, `ORCHESTRATION_DECISION`, `INPUT_PROCESSING`, `CONVERSATION`, `REPORT_ASSEMBLY`, `EXPORT` |
| `validate_error_causes` | Unique identifiers, one run, resolvable and acyclic causes |
| `reject_sensitive_content`, `require_summary` | The shared [security checks](#security-and-immutability) |

An existing `InferenceFailure`, `AgentFailure`, `OrchestrationFailure`, `ConversationFailure`, or `InputProcessingFailure` is kept unchanged as `component_failure`. It fits only its own origin (a failure reporting an unresolved skill may also originate in `SKILL_RESOLUTION`), and `code` is then its category value, so component distinctions are not merged into generic ones. Causes are those declared; none is inferred. No exception object, stack trace, or provider response has a field.

### Execution Evidence

| Contract | Fields or purpose |
|---|---|
| `ExecutionIdentity` | Run and synthetic case; optionally experiment, version, condition, dataset, experiment seed, repetition index |
| `AuthorizedConfiguration` | The CRA-33 architecture, budget, conversation, compatibility, parameter selection, repetition, and model catalog, held by value |
| `SoftwareProvenance` | Software version or commit, runtime name and version, environment references |
| `InferenceEvidence` | Consumer and role, requested and effective model and parameters, parameter outcomes, outcome, finish reason, usage, failure |
| `SectionEvidence` | Section identity and type, run, report-generation inferences, agent execution |
| `AgentEvidence` | Agent identity and version, request, assigned model and skills, used skills, inferences, outcome, section, step |
| `OrchestrationEvidence` | Orchestrator descriptor, ordered decisions, orchestration outcome |
| `ContextEvidence` | Consumer, case and revision, supplied facts and previous sections in order, execution and conversation references |
| `ResourceEvidence`, `TokenTotal`, `ExecutionDuration`, `ObservedCount` | Coverage, token sums, end-to-end duration, clarification questions, counts |
| `BudgetAssessment` | Limit, observed consumption, coverage, compliance |
| `ArtifactReference` | Artifact, run, format, logical reference, report, section, supplied digest |
| `ExecutionRecord` | Everything above, the errors, and the overall outcome |
| `Deviation`, `find_deviations` | Differences between authorized conditions and evidence |
| `validate_execution_identity`, `validate_execution_record` | Checks against a supplied experiment, case snapshots, and conversation states |

Enumerations: `ExecutionOutcome`, `ConsumerRole`, `MeasurementCoverage`, `TokenDimension`, `TotalBasis`, `BudgetCompliance`, `ArtifactFormat`, and `DeviationCode`.

### Identity and Repetition

All identifiers and seeds are supplied; none is generated. An execution has either all experiment fields or none, so a standalone run invents no experiment or dataset. The experiment seed is distinct from the inference seed; `SeedApplication` states how they relate. `repetition_index` is **zero-based** within one seed: `0 <= repetition_index < repetitions_per_seed`.

### Authorized Conditions and Actual Evidence

| Kind | Where it is |
|---|---|
| Declared configuration | `AuthorizedConfiguration` |
| Requested conditions | `requested_model`, `requested_parameters`, assigned model and skills |
| Effective conditions | `effective_model`, `effective_parameters`, `parameter_outcomes` |
| Deviations | `find_deviations(record, case_contexts)` |
| Unavailable evidence | `ExecutionRecord.unavailable_evidence()` and `None` values |

A record rejects evidence that **contradicts itself**: another run, duplicate or dangling references, a misattributed consumer or role, or an impossible outcome. It does not reject evidence that a run **departed from its configuration**, such as another model, an unauthorized fact, coordination inference under deterministic orchestration, or an exceeded budget; those are listed as deviations. Finding none does not show compliance.

The authorized execution policy is compared with the ordered agent executions. An execution is reported when an agent dependency is unmet by the executions before it, or, under `FAIL_FAST`, when it follows a partial or failed agent. A predecessor that is recorded nowhere counts as missing only with complete agent coverage, and one without an observed result is not treated as failed. The configuration is never changed to match what happened. An identifier alone does not reconstruct a configuration the record does not hold.

An observed orchestration outcome of `CLARIFICATION_REQUIRED` under `PROCEED_WITH_UNRESOLVED_FACTS` is a demonstrated violation, reported against the run. The opposite case cannot be established: the trace holds clarification references, not their status when generation occurred. Under `WAIT_FOR_CLARIFICATION`, neither unresolved references, their absence, nor a successful generation shows compliance or violation. Detecting such a violation needs execution-time evidence that these contracts do not necessarily provide, so this is unavailable evidence, not a finding.

### Inference Roles

| `ConsumerRole` | Authorized assignment |
|---|---|
| `REPORT_GENERATION` | The architecture's generation or agent assignments |
| `COORDINATION` | The orchestrator's assignment |
| `INPUT_PROCESSING` | None declared by the configuration contracts |
| `CONVERSATION_HANDLING` | None declared by the configuration contracts |

Input processing and conversation inferences need no agent or orchestration evidence. Since no assignment exists for them, their consumer, model, and parameters are neither authorized nor reported as a departure: `unavailable_evidence()` lists them as `.authorization`. Observed differences between their requested and effective conditions are still deviations. They do not affect the [architecture classification](architecture-variants.md#model-identity), which concerns report-generation models only.

### Parameters and Content

Effective values are never derived from requested ones, and an unknown revision stays unknown. Provider options are preserved as the model contracts hold them, including nested mappings and sequences, immutably and in order. Parameter statuses and inference outcome rules are those of the [model abstraction](#model-abstraction-contracts). The record keeps no prompt, message, generated text, fact value, or section content. Software version alone does not guarantee an identical environment.

Agent executions are listed in execution order. Assigned and used skills are separate, with exact versions. Orchestration decisions refer to coordination inferences of their orchestrator only; their reason is a short operational note, not model reasoning. A monolithic run records inferences and no agent. Supplied context order is evidence and may matter experimentally; fact authorization remains order-independent and by key, and is checked only when the case snapshot is supplied.

### Measurements and Budgets

Per-inference tokens and durations stay in `InferenceUsage`. `ResourceEvidence` states whether the recorded inference calls (of every role) and agent executions are `COMPLETE`, `PARTIAL`, or `UNAVAILABLE`. A count with partial coverage is a lower bound; an unavailable one has no value, and zero is an observation. Agent executions are not inference calls.

A `TokenTotal` is supplied, not computed. It states its **accounting scope** (the inference roles it covers and whether unsuccessful calls count), its provenance, and its basis:

| `TotalBasis` | Meaning | Check against the record |
|---|---|---|
| `PER_CALL` | Sum of recorded per-inference measurements of one source and measurement scope | Must equal them; `COMPLETE` needs every call in scope recorded and measured |
| `INDEPENDENT` | Aggregate observed as such by a provider or environment; needs no per-call value | A `COMPLETE` one cannot be below the recorded measurements, and equals them when every call in scope is recorded and measured |

Declaring an independent total `COMPLETE` states that it covers its whole accounting scope; it needs a known measurement scope. Use `PARTIAL` when coverage cannot be established. With three calls and two reports, their sum is `PARTIAL`, never the total. Totals are never added, and no per-call value is derived from one. They are compared only when scope and provenance match, or when, for the same source and known measurement scope, one accounting scope contains another: a contained total cannot exceed a complete one. A positive independent total is rejected when a complete record shows no call in its scope. A generation-scoped total names report generation, and coordination if included; an end-to-end total names every role it covers. `total_tokens` is independent of input plus output. End-to-end duration is its own observation and is never a sum of inference durations.

`ExecutionRecord.budget_assessments()` compares each stated limit with the evidence under the budget's accounting scope: report generation, coordination if the budget includes it, and unsuccessful calls if it includes them. Input processing and conversation calls never count against it.

| Compliance | Requires |
|---|---|
| `WITHIN_LIMIT` | Complete coverage of exactly that accounting scope, at or below the limit |
| `EXCEEDED` | A supplied total, even partial or narrower in accounting scope, or one call above the limit |
| `UNCONFIRMED` | Anything else |

For token limits, only measurements of a **known measurement scope** support either conclusion. A measurement of `UNKNOWN` scope, or a total that states none, is kept as recorded, with its value, provenance, and coverage, and remains useful evidence, but it confirms neither compliance nor exceedance. Complete coverage of the recorded calls does not resolve what each measurement includes. It also does not disturb what applicable known-scope evidence establishes. Where it is the only token evidence, the assessment reports no observed amount. Budgets declare no measurement scope, so both known scopes are eligible; they are not thereby equivalent for analysis. Inference-call limits do not depend on measurement scope.

Token calls are not added up to detect an excess; that needs a supplied total. A total over more or fewer roles than the budget cannot establish compliance. Exceeding a budget does not invalidate a record, and equal token budgets do not establish equal computational cost.

### Execution Outcomes

The overall outcome is separate from inference, agent, orchestration, and conversation outcomes and from artifact export.

| Outcome | Requires |
|---|---|
| `SUCCESS` | A report reference and a completed report-generation inference; every recorded agent succeeded (at least one for multi-agent); section evidence for every required section type; no error other than trace handling |
| `PARTIAL` | An error and some available result |
| `FAILED` | An error; earlier results may be present |
| `CANCELLED` | Nothing further; not a technical failure |
| `CLARIFICATION_REQUIRED` | Unresolved clarification references; no report and no error other than trace handling |

Failures before any inference and after successful generation are representable. The configuration may be absent only for a failed or cancelled run with no inference, agent, or orchestration evidence. ### Structural Report Completeness

`SUCCESS` requires a `SectionEvidence` for every type in the architecture's `required_section_types`, which must declare at least one. Each rests on successful report-generation inferences that did not end at the token limit or through a content filter. In a multi-agent run it names the agent execution that produced it; a monolithic run needs no agent. A report reference alone proves nothing. Other outcomes may hold incomplete section evidence.

**Technical success is not experimental compliance.** A successful run may still show another effective model, adjusted parameters, unauthorized context, an exceeded budget, or a section type other than its agent declares; `find_deviations` reports these. A successful run may also carry trace-handling errors, so success does not imply complete evidence. Success claims nothing about factual correctness, legal correctness, or report quality.

### Artifact References

Formats are `PDF`, `DOCX`, and `JSON`; several may coexist. A reference is a logical name: absolute paths, URLs, query strings, and parent references are rejected. A valid reference does not show that the artifact exists, and no digest is computed.

### Security and Immutability

Records are frozen and collections are tuples. Trace-owned and nested text is checked for recognizable credential forms and token shapes, and mapping keys naming a credential or a raw payload, and authentication headers written as name-value pairs, are rejected at any depth. Descriptions, decision reasons, and parameter details are single lines of bounded length. Provider options carry no size limit. The authorized configuration includes authored instructions and passes the same checks.

**These checks are not secret scanning.** An arbitrary secret or pasted payload without a recognizable form or key is not detected, and neither is personal information. Whoever builds a record remains responsible for sanitizing it.

### Limitations

Validation does not show that every operation was recorded, that a value or declared coverage is true, or that an artifact, report, or section exists. Future runtime collectors are responsible for accurate and complete evidence. Finding no deviation does not establish compliance. Coverage of calls is declared for the run as a whole, not per role.

### Running the Trace and Error Contract Tests

```bash
python -m pytest tests/contracts/trace tests/contracts/errors
```

## Cross-Contract Integration Tests

Status: **Implemented** (Phase 02, work item CRA-35) in `tests/integration/`. The per-package tests above check each contract on its own; these tests check that the packages fit together. One synthetic case is composed only through the public contracts and their validators: an original audio artifact and its derived transcript, the case context and conversation built from them, an authorized experimental condition, the orchestration request derived from it, agent requests with simulated inference responses, the resulting sections and report document, and the execution record and structured errors.

| Objective | Covered in |
|---|---|
| INT-01 Input and domain | `test_input_conversation.py` |
| INT-02 Domain and conversation | `test_input_conversation.py` |
| INT-03 Configuration and orchestration | `test_generation_contracts.py` |
| INT-04 Orchestration, agent and model | `test_generation_contracts.py` |
| INT-05 Agent and skill | `test_generation_contracts.py` |
| INT-06 Agent and report | `test_generation_contracts.py` |
| INT-07 Experiment and execution trace | `test_experiment_trace.py` |
| INT-08 Component failure and structured error | `test_error_propagation.py` |
| INT-09 Inference usage and budget | `test_experiment_trace.py` |
| INT-10 Cross-contract lifecycle | `test_contract_lifecycle.py` |

Each objective has accepted and rejected cases. The lifecycle covers a successful run, a partial run whose failure is attributed from inference to agent to orchestration, a waiting clarification policy, and contradictory trace references.

The scenario is a test-only composition, not a generation pipeline. It adds no production code and exercises no provider, agent, orchestrator, processor, handler, assembler, exporter, runner, or collector, since none exists. Passing shows that the contracts accept and reject the same evidence consistently at their boundaries; it does not show that operational components will produce such evidence. The accepted limitations of each contract still apply.

```bash
python -m pytest tests/integration
```

## Report Structure and Export Contracts

Status: **Implemented** for the structured representation (`ReportSection`, `ReportDocument`; see [Domain Contracts](#domain-contracts)); **Planned: later phases** for assembly and serialization.

- A `ReportDocument` is assembled from `ReportSection` results only.
- The structured representation does not depend on JSON, PDF, or DOCX. Each format is a separate serialization of it.
- No document templates or rendering dependencies are defined at this stage.

## Interface Responsibility Summary

| Interface | Provided by | Used by |
|---|---|---|
| Inference boundary | Any `ModelProvider` implementation (currently only the planned `LocalModelProvider`) | Agents |
| Agent execution | Agents | Orchestrator |
| Orchestration | Orchestration strategies | Experimental execution |
| Skill resolution | Skills registry | Orchestrator; agents receive resolved definitions |
| Case context | Conversation state and case context | Orchestrator |
| Input processing | Multimodal input layer | Conversation state and case context |
| Conversation handling | Conversation state and case context | Programmatic callers, experimental execution |
| Report assembly | Report assembly | Orchestrator |
| Export | Report export | Orchestrator, experimental execution |
| Trace emission | Execution trace | All generation components, one way |
| Artifact access | Execution trace and report artifacts | Independent evaluation |
