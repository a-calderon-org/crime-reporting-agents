# Components and Dependency Boundaries

This document defines the responsibility of each logical component and the dependency boundaries between them. For the overall picture and the status terminology, see [overview.md](overview.md). For the conceptual contracts exchanged between components, see [contracts.md](contracts.md).

No component is operational today. The data contracts that components exchange for inputs, case information, clarification, conversation state, and report structure are implemented (see [contracts.md](contracts.md#domain-contracts)), as are the [model abstraction contracts](contracts.md#model-abstraction-contracts) of the inference boundary, the [agent and skill contracts](contracts.md#agent-and-skill-contracts), and the [input and conversation contracts](contracts.md#input-and-conversation-contracts); the components themselves are **Planned**. Their status is given in [overview.md](overview.md#logical-components).

## Component Responsibilities

### 1. Multimodal Input Layer

- **Responsibility:** accept text, audio, structured forms, and documents, and turn each into an `InputArtifact` that keeps a reference to its original source and its language.
- **Produces:** input artifacts and the candidate facts extracted from them.
- **Does not:** generate report content, call report-generation agents, or decide what is missing from a case.
- **Independence:** input processing is independent of the report-generation agents. Changing how an input is processed does not change any agent.
- **Current state:** the [input contracts](contracts.md#input-contracts) and the `InputProcessor` protocol exist in `src/contracts/inputs/`. No processor, transcription, or extraction exists.

### 2. Conversation State and Case Context

- **Responsibility:** keep conversation history, conversation state, the consolidated case context, the original input artifacts, and pending clarification requests as separate, related concepts. Identify missing and contradictory information and raise clarification requests.
- **Produces:** the `CaseContext` from which agents receive their context, and `ClarificationRequest` items.
- **Does not:** write report narrative or choose models.
- **Boundary:** clarification is bounded. When information cannot be supplied, it remains explicitly unresolved in the case context.
- **Current state:** the [conversation contracts](contracts.md#conversation-contracts) and the `ConversationHandler` protocol exist in `src/contracts/conversation/`. No handler, consolidation, gap or conflict detection, question generation, or persistence exists.

### 3. Central Orchestrator

- **Responsibility:** coordinate the generation of one report: choose which agents run and in what order, distribute context, apply the configured model and skill assignments, handle clarification, collect section results, propagate failures, and emit trace records.
- **Interface:** a strategy-neutral orchestration contract, so that deterministic and LLM-based strategies can both be used. See [orchestration.md](orchestration.md).
- **Does not:** call providers directly, parse input media, render documents, or read evaluation results.

### 4–6. Introduction, Development, and Conclusion Agents

All three conform to one common execution contract.

| Agent | Produces | Must not |
|---|---|---|
| Introduction Agent | The introductory section, from the relevant case information and initial circumstances | Include narrative that belongs to the main account |
| Development Agent | The main narrative of the reported events and relevant circumstances | Present generated narrative as verified fact |
| Conclusion Agent | The closing section, from the available case information | Invent investigative actions or state unsupported legal conclusions |

Each agent receives explicitly defined context, an assigned model reference, and assigned skills, and returns a structured section result. Specialization results from responsibilities, assigned context, instructions, and skills. The three agents do not form an implementation hierarchy.

**Current state:** the common [agent contracts](contracts.md#agent-and-skill-contracts) exist. No agent definition or agent implementation exists.

### 7. Skills Registry and Declarative Skills

- **Responsibility:** provide reusable, versioned, declarative skills stored as `SKILL.md` files, and resolve which skills are assigned to which agent in a run.
- **Properties of a skill:** identifiable, versionable, reusable, independently configurable, associated with defined responsibilities and inputs, and traceable in execution records.
- **Boundary:** skills are separate from agent implementation code. A skill cannot execute arbitrary code, access credentials, select providers, or modify experimental conditions. It is instruction content, not behavior.
- **Current state:** the skill contracts and the `SkillRegistry` protocol exist. No registry, loader, or skill exists.

### 8. Model Provider Boundary

- **Responsibility:** be the single inference boundary used by agents. It is the existing `ModelProvider` protocol: it accepts provider-independent inference requests and returns provider-independent responses. It is a contract, not a routing component: no gateway, provider registry, or automatic provider selection is part of the approved design.
- **Carries:** model identification and revision references, declared capabilities and limitations, requested and effective inference parameters, observable token usage and latency, and structured execution failures.
- **Boundary:** unsupported capabilities or parameters produce an explicit outcome and are never silently discarded. Single-model and multi-model configurations are both expressible.
- **Current state:** the contracts and the `ModelProvider` protocol exist in `src/contracts/models/`. No implementation, gateway, routing, or provider selection exists.

### 9. Local Model Provider

- **Responsibility (approved design, Phase 03):** one concrete implementation of `ModelProvider`, named `LocalModelProvider`, executing inference exclusively on local model artifacts with Hugging Face Transformers on PyTorch, the only inference engine. It isolates everything specific to that runtime, including device handling, numerical precision, chat templates, and tokenization. Several configurable local models are served sequentially, one loaded at a time. See [local-inference.md](local-inference.md).
- **Boundary:** only the local provider may depend on Transformers or PyTorch. It performs no automatic downloads, fallback, retries, input truncation, or parameter adjustment during inference. Small internal modules for configuration, parameter handling, model lifecycle, measurements, and structured failures are responsibilities of the provider, not additional routing layers.
- **Future extensibility:** other `ModelProvider` implementations, such as a remote one, remain architecturally possible because consumers depend only on the protocol. Any such implementation requires separate authorization and is outside the current scope.
- **Current state:** `LocalModelProvider` is implemented (CRA-39, `src/models/provider.py`) with controlled inference conditions (CRA-40, with the private `src/models/_conditions.py`), and single-model lifecycle and inference measurements (CRA-41), verified only with test doubles. `src/model_runner.py` is a legacy technical reference, is not the provider, and is replaced under the [controlled replacement strategy](local-inference.md#legacy-replacement-strategy).

### 10. Report Assembly and Export

- **Responsibility:** assemble section results into a structured `ReportDocument`, then serialize or render it as JSON, PDF, or DOCX.
- **Boundary:** assembly consumes structured section results only. The structured representation is independent of any presentation format, and each output format is a separate serialization of it.

### 11. Experimental Execution Infrastructure

- **Responsibility:** run configured experiments: select the architecture variant, the model assignments, the skill assignments, the orchestration strategy, and the context distribution strategy through explicit configuration, run it over synthetic cases, and keep the runs traceable.
- **Does not:** change conditions in response to results, and does not evaluate report quality.

### 12. Independent Evaluation and Human Review

- **Responsibility:** assess generated reports and execution records after the fact, through human review and independent evaluation procedures.
- **Boundary:** it consumes generated artifacts without being part of the generation workflow. See [experimental-architecture.md](experimental-architecture.md#independent-evaluation-boundary).

### 13. Execution Trace and Research Artifacts

- **Responsibility:** receive and keep the records that describe each run and the artifacts it produced, so that results can be tied to the conditions that produced them.
- **Contracts:** [execution trace and error contracts](contracts.md#execution-trace-and-error-contracts) are implemented, including attribution of input processing and conversation inference. Collection and storage are not.
- **Boundary:** records are written one way from the generation side and influence no model, prompt, skill, orchestration, or experimental configuration. Unavailable measurements are represented as unavailable. Records are built to exclude credentials and secrets; the checks are bounded.

## Dependency Boundaries

The following rules apply to all components.

1. Agents depend on common contracts, not on concrete model providers.
2. A provider implementation isolates provider-specific details. Only a provider implementation, currently `LocalModelProvider`, may import (lazily, only inside `src/models/provider.py`) an inference runtime such as Transformers or PyTorch.
3. Agents receive explicitly defined context and assigned skills. They do not reach into shared mutable state.
4. The central orchestrator coordinates execution. Agents do not select or invoke one another.
5. Skills remain separate from agent implementation code.
6. Input processing is independent of the report-generation agents.
7. Report assembly consumes structured section results.
8. Operational configuration (`config/`) is separate from research profiles (`profiles/`). See [configuration.md](configuration.md).
9. Experimental execution controls the selected architecture and model assignments through explicit configuration.
10. Independent evaluation consumes generated artifacts. It is not part of the generation workflow.
11. Generation components must not depend on evaluation results.
12. Circular dependencies between major components are avoided.

### Dependency Direction

An arrow means "depends on" (imports or calls). The graph is acyclic. Contracts are a leaf: they depend on no component.

```mermaid
flowchart TD
    EXP["Experimental execution"]
    ORCH["Central orchestrator"]
    AGENTS["Agents"]
    SKILLS["Skills registry"]
    PB["ModelProvider boundary"]
    LOCAL["LocalModelProvider<br/>(implemented, controlled conditions)"]
    ENGINE["Transformers and PyTorch"]
    IN["Input layer"]
    CTX["Conversation state and case context"]
    ASM["Report assembly and export"]
    EVAL["Independent evaluation"]
    CON["Common contracts"]

    EXP --> ORCH
    EXP --> CON
    ORCH --> AGENTS
    ORCH --> CTX
    ORCH --> ASM
    ORCH --> CON
    AGENTS --> SKILLS
    AGENTS --> CON
    AGENTS --> PB
    PB --> CON
    LOCAL --> PB
    LOCAL --> ENGINE
    LOCAL --> CON
    IN --> CON
    CTX --> CON
    ASM --> CON
    SKILLS --> CON
    EVAL --> CON
```

Notes on reading the graph:

- Agents reach models only through the `ModelProvider` boundary, which belongs to `CON` (`PB` is shown for clarity). The orchestrator supplies a provider to agents at run time; no agent imports `LOCAL` or `ENGINE`. The intended inference direction is: future consumers, the `ModelProvider` boundary, `LocalModelProvider`, then Transformers and PyTorch. `LOCAL` is implemented with controlled inference conditions; functional model compatibility is unverified.
- The input layer and the conversation state feed the orchestrator through the case-context contract; neither depends on any agent.
- Evaluation has no inbound arrow from any generation component, and no generation component has an arrow to evaluation. Evaluation reads artifacts through the trace and artifact contracts.
- The trace and error contracts are part of `CON`. Records flow out of generation; no component reads them back, and the orchestration package keeps its own minimal `OrchestrationTraceSink` without depending on them.

### Verified Dependencies Within the Contracts

Only `CON` is implemented, so only its internal dependencies can be verified today. A static inspection of the imports under `src/` (CRA-35) shows an acyclic graph in which `src.domain` imports no other project module, the skill contracts import none, the trace contracts are imported by no other package, and no contract imports `src/model_runner.py`, `src/utils.py`, a provider SDK, or anything outside the Python standard library. Rules 1 to 12 above that concern operational components remain design commitments until those components exist.

## Component Interaction Summary

| From | To | Through |
|---|---|---|
| Input layer | Case context | Input artifacts and candidate observations |
| Case context | Orchestrator | Consolidated case context and open clarifications |
| Orchestrator | Agents | Explicit context, model reference, assigned skills |
| Agents | Model provider boundary | Provider-independent inference requests |
| Model provider boundary | Local model provider (planned) | The `ModelProvider` protocol |
| Agents | Orchestrator | Structured section results |
| Orchestrator | Report assembly | Structured section results |
| Report assembly | Export | Structured report document |
| Experimental execution | Orchestrator | Explicit experiment configuration |
| Generation components | Trace | One-way execution records |
| Trace and report artifacts | Evaluation and review | Read-only artifacts |
