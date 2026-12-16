# Architecture Overview

This document gives the overall architecture of Crime Reporting Agents and states what exists today. The other documents in this directory describe the parts in detail:

| Document | Content |
|---|---|
| [components.md](components.md) | Components, responsibilities, and dependency boundaries |
| [contracts.md](contracts.md) | Conceptual contracts and interface responsibilities |
| [data-flow.md](data-flow.md) | Information flows and conversational boundaries |
| [orchestration.md](orchestration.md) | Central coordination and interchangeable strategies |
| [experimental-architecture.md](experimental-architecture.md) | Benchmarking, ablation, evaluation boundary, and traceability |
| [configuration.md](configuration.md) | Operational configuration and research profile separation |
| [architecture-variants.md](architecture-variants.md) | Monolithic, single-model, and multi-model variant configuration |
| [computational-budgets.md](computational-budgets.md) | Equivalent and natural budget configuration |

## Purpose

The project is an experimental research prototype. Its primary objective is to **benchmark AI models and run controlled architectural ablation experiments**. Police report generation is the application domain through which those experiments are conducted.

The architecture therefore has to make the following possible:

- Comparing models under identical conditions.
- Varying one architectural factor at a time: model, agent decomposition, skills, orchestration strategy, context distribution, and computational budget.
- Recording the exact conditions behind every result.
- Confirming or rejecting the research hypotheses. Multi-agent generation is not assumed to outperform monolithic generation, and a monolithic baseline is part of the design.

All experimental data is synthetic. Real police data is excluded.

## Status Terminology

Every document in this directory labels components with one of three statuses.

| Status | Meaning |
|---|---|
| **Implemented** | Exists in the repository today. |
| **Planned: Phase 02** | A contract (interface and data shape) is to be defined and tested in Phase 02. No concrete runtime behavior accompanies it. |
| **Planned: later phases** | A concrete implementation to be built after the contracts exist. |

A component labelled as planned is not operational. Nothing described in this directory other than the items in [Current Implementation Status](#current-implementation-status) can be executed today. The domain, model abstraction, agent, skill, orchestration, input, conversation, configuration, experiment, trace, and error contracts are data representations and interfaces: they can be constructed and validated but perform no workflow or inference.

## Approved Architecture

The system is a **centralized, modular, model-agnostic multi-agent architecture**. A central orchestrator coordinates three specialized agents (Introduction, Development, Conclusion). The agents obtain their instructions from declarative definitions and assigned skills, and reach AI models only through a common model boundary. Report content is kept in a structured form that is independent of its export format.

The components operate within a **single Python process** and call one another through programmatic interfaces. Logical modularity does not imply distributed deployment. The architecture contains no microservices, REST APIs, frontend applications, messaging infrastructure, or production deployment mechanisms.

### Logical Components

| # | Component | Role | Status |
|---|---|---|---|
| 1 | Multimodal input layer | Turns text, audio, forms, and documents into input artifacts | Input contracts implemented; later phases (processing) |
| 2 | Conversation state and case context | Holds the consolidated case information and the state of the interaction | Domain and conversation contracts implemented; later phases (behavior) |
| 3 | Central orchestrator | Coordinates agent execution for one report | Orchestration contracts implemented; later phases (orchestrator and strategies) |
| 4 | Introduction Agent | Produces the introductory section | Agent contract implemented; later phases (agent) |
| 5 | Development Agent | Produces the main narrative section | Agent contract implemented; later phases (agent) |
| 6 | Conclusion Agent | Produces the closing section | Agent contract implemented; later phases (agent) |
| 7 | Skills registry and declarative skills | Supplies versioned `SKILL.md` instructions to agents | Skill contracts implemented; later phases (registry and skills) |
| 8 | Model provider boundary | Single inference boundary used by agents: the `ModelProvider` protocol | Model abstraction contracts implemented |
| 9 | Local model provider | One concrete `ModelProvider`, `LocalModelProvider`, running Transformers and PyTorch locally | Implemented in Phase 03 (CRA-39, CRA-40, CRA-41) with controlled inference conditions, single-model lifecycle, and inference measurements; verified only with test doubles. `src/model_runner.py` is a legacy reference only. See [local-inference.md](local-inference.md) |
| 10 | Report assembly and export | Combines sections into a report and serializes it as JSON, PDF, or DOCX | Report structure contracts implemented; later phases (assembly and export) |
| 11 | Experimental execution infrastructure | Runs configured experiments and benchmarks | Configuration and experiment contracts implemented; draft declarations; later phases (runner) |
| 12 | Independent evaluation and human review | Assesses generated artifacts outside the generation workflow | Planned: later phases |
| 13 | Execution trace and research artifacts | Records the conditions and outputs of every run | Trace and error contracts implemented; later phases (collection and storage) |

### Architecture Diagram

Solid arrows show the direction of use during generation. The evaluation side only reads artifacts that generation has already produced.

```mermaid
flowchart LR
    subgraph Generation["Generation workflow"]
        direction TB
        IN["Multimodal input layer"]
        CTX["Conversation state<br/>and case context"]
        ORCH["Central orchestrator"]
        AGENTS["Introduction, Development,<br/>and Conclusion agents"]
        SKILLS["Skills registry<br/>and declarative skills"]
        PB["ModelProvider<br/>boundary"]
        LOCAL["LocalModelProvider<br/>(implemented, controlled conditions)"]
        ASM["Report assembly<br/>and export"]
        IN --> CTX
        CTX --> ORCH
        ORCH --> AGENTS
        AGENTS --> SKILLS
        AGENTS --> PB
        LOCAL -.->|"implements"| PB
        ORCH --> ASM
    end

    EXP["Experimental execution<br/>infrastructure"]
    TRACE["Execution trace and<br/>research artifacts"]
    EVAL["Independent evaluation<br/>and human review"]

    EXP -->|"configures and starts"| ORCH
    ORCH -.->|"emits records"| TRACE
    AGENTS -.->|"emits records"| TRACE
    PB -.->|"emits records"| TRACE
    ASM -->|"generated reports"| TRACE
    TRACE -->|"artifacts, read-only"| EVAL
```

The dotted arrows are one-way emissions: a component hands records to the trace contract and never reads them back.

## Architectural Principles

1. **Contracts first.** Components interact through explicit contracts. Concrete implementations depend on contracts; contracts depend on nothing concrete.
2. **Model agnosticism.** Agents never depend on a provider SDK. Provider and inference-runtime details are confined to provider implementations, currently `LocalModelProvider`.
3. **Explicit inputs.** An agent receives explicitly defined context, an assigned model, and assigned skills. It holds no hidden state shared with other agents.
4. **Faithful provenance.** Information in a case is attributed to its source. Reported statements are distinct from verified facts, and generated narrative never silently becomes source information.
5. **Explicit unknowns.** Missing, contradictory, pending, and not-applicable information are represented as such and are never filled in by inference.
6. **Controlled experiments.** Experimental conditions are set by explicit configuration. Nothing observed during or after a run alters them automatically.
7. **Independent evaluation.** Generation does not depend on evaluation results, and evaluation is not part of the generation workflow.
8. **Honest measurement.** Unavailable measurements, such as token usage a provider does not report, are recorded as unavailable and never estimated silently.
9. **No secrets in records.** Execution records contain no credentials, API keys, tokens, or other operational secrets.
10. **No unnecessary layers.** Abstractions exist where a boundary is required by the principles above. Agent specialization comes from responsibilities, context, instructions, and skills rather than from implementation hierarchies.

## Current Implementation Status

The repository contains a minimal foundation and the domain, model abstraction, agent, skill, orchestration, input, conversation, configuration, experiment, trace, and error contracts. It contains no part of the architecture above that can be run as a multi-agent system.

| Item | Status | Notes |
|---|---|---|
| `src/model_runner.py` | Implemented | Local text generation with Hugging Face causal language models. A legacy technical reference for local inference; not the `LocalModelProvider`, inconsistent with the approved architecture, and preserved until its [controlled replacement](local-inference.md#legacy-replacement-strategy). |
| `src/utils.py` | Implemented | Loads `config/models.yaml`. |
| `config/models.yaml` | Implemented | Initial operational model list; not the final experimental selection. |
| `profiles/` | Implemented (empty) | Placeholder for future research profiles. No schema exists. |
| `src/domain/` | Implemented | Immutable domain contracts for inputs, case information, clarification, conversation state, and report structure. Data and structural validation only; no behavior. See [contracts.md](contracts.md#domain-contracts). |
| `tests/domain/` | Implemented | Contract tests for the domain entities, using synthetic data only. Run locally and by the Contract Tests CI job. |
| `src/contracts/models/` | Implemented | Immutable model abstraction contracts and the synchronous `ModelProvider` protocol. No provider implements them. See [contracts.md](contracts.md#model-abstraction-contracts). |
| `tests/contracts/models/` | Implemented | Contract tests for the model abstraction, using synthetic data and test-only stand-ins. Run locally and by the Contract Tests CI job. |
| `src/contracts/skills/` | Implemented | Declarative skill identity, inputs, definitions, and the `SkillRegistry` protocol. No registry or skill exists. See [contracts.md](contracts.md#agent-and-skill-contracts). |
| `src/contracts/agents/` | Implemented | Agent descriptors, assigned context, requests, results, failures, request-to-result validation, and the `Agent` protocol. No agent exists. |
| `tests/contracts/agents/`, `tests/contracts/skills/` | Implemented | Contract tests using synthetic data and test-only implementations. Run locally and by the Contract Tests CI job. |
| `src/contracts/orchestration/` | Implemented | Strategy-neutral orchestration contracts, request-to-result validation, and the `Orchestrator` and `OrchestrationTraceSink` protocols. No orchestrator or strategy exists, and none has been executed. See [contracts.md](contracts.md#orchestration-contracts). |
| `tests/contracts/orchestration/` | Implemented | Contract tests using synthetic data and test-only implementations. Run locally and by the Contract Tests CI job. |
| `src/contracts/inputs/` | Implemented | Language policy, candidate observations, processing requests, results, and failures, request-to-result validation, and the `InputProcessor` protocol. No processor exists. See [contracts.md](contracts.md#input-and-conversation-contracts). |
| `src/contracts/conversation/` | Implemented | Messages, history, clarification budget and termination, snapshots, requests, results, progression and request-to-result validation, and the `ConversationHandler` protocol. No handler exists. |
| `tests/contracts/inputs/`, `tests/contracts/conversation/` | Implemented | Contract tests using synthetic data and test-only stand-ins. Run locally and by the Contract Tests CI job. |
| `src/contracts/configuration/` | Implemented | Model catalog, architecture variants, context, budgets, compatibility, and conversation conditions. See [contracts.md](contracts.md#configuration-and-experiment-contracts). |
| `src/contracts/experiments/` | Implemented | Experiment definitions, conditions, comparisons, seeds, and synthetic dataset references. No runner exists. |
| `tests/contracts/configuration/`, `tests/contracts/experiments/` | Implemented | Contract tests using synthetic data. Run locally and by the Contract Tests CI job. |
| `src/contracts/errors/` | Implemented | Common structured error with origin, attribution, preserved component failures, and causal references. See [contracts.md](contracts.md#execution-trace-and-error-contracts). |
| `src/contracts/trace/` | Implemented | Execution record, evidence contracts, measurements, budget assessments, artifact references, and consistency checks. No collector or storage exists. |
| `tests/contracts/trace/`, `tests/contracts/errors/` | Implemented | Contract tests using synthetic data. Run locally and by the Contract Tests CI job. |
| `tests/integration/` | Implemented | Cross-contract integration tests: one synthetic case composed across all contract packages. Structural compatibility only; no operational component is exercised. Run locally and by the Contract Tests CI job. See [contracts.md](contracts.md#cross-contract-integration-tests). |
| `config/experiments/` | Draft declarations | Three preliminary experiment configurations. Nothing loads or executes them. See [configuration.md](configuration.md#preliminary-experimental-configurations). |
| `config/architectures/`, `config/budgets/` | Draft declarations | Three architecture variants and two budget modes with open decisions. Nothing loads them. |
| `.github/workflows/ci.yml` | Implemented | Static Validation and Contract Tests jobs. Both are required status checks for `main`. |
| [Local inference foundation](local-inference.md) | Local model catalog and provider implemented | Approved Phase 03 design, environments, dependency status, replacement strategy, and the implemented local model catalog (`src/models/`). `LocalModelProvider` implements controlled inference conditions, verified only with test doubles. Provisional runtime dependencies are declared in `requirements.txt` and not yet verified. |
| Architectural documentation | Implemented (this directory) | Describes the target architecture. It is documentation, not code. |
| Everything else in the component table above | Not implemented | See the statuses in the table. |

## Architectural Constraints

- Single Python process; programmatic interfaces only.
- No HTTP servers, web frameworks, frontend applications, authentication infrastructure, messaging infrastructure, or production deployment.
- No model training, fine-tuning, adaptive model selection, or feedback-driven optimization.
- No automated report-quality evaluation, adjudication, or correction loops inside the generation workflow.
- Experimental data is synthetic only.
- Development artifacts are written in English. The language of user-provided information and of generated reports is configurable.
