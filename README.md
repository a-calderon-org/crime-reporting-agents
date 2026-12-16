# Crime Reporting Agents

## Project Overview

Crime Reporting Agents is an **experimental research prototype**. It studies the design, implementation, and evaluation of a modular, multimodal, model-agnostic, multi-agent AI architecture that generates police reports from information provided by police officers.

The planned design uses specialized AI agents coordinated by a central orchestrator. See [Architecture](#architecture).

> **Status:** the repository is undergoing architectural preparation. The multi-agent system described here is **not implemented yet**. See [Current Repository Status](#current-repository-status).

## Research Objective

The primary objective is to **comparatively evaluate the performance of different AI models within a multi-agent report generation architecture**.

Benchmarking and controlled ablation studies will be used to investigate:

- Differences in performance between AI models.
- Contributions of individual architectural components.
- Performance across specialized agent responsibilities.
- Effects of agent specialization, Markdown-based skills, and conversational interactions.
- Differences between single-model and multi-model configurations.
- Report quality and factual consistency.
- Execution reliability, computational performance, and resource consumption.

Every experimental finding will be associated with the specific conditions under which it was obtained.

## Architecture

The approved target architecture is a **centralized, modular, model-agnostic multi-agent architecture**. A central orchestrator coordinates an Introduction Agent, a Development Agent, and a Conclusion Agent. Agents receive explicitly defined context and declarative skills, and reach AI models only through a common model boundary, so local and remote models are interchangeable. Report content is kept in a structured form that is independent of its export format. Components are designed to run within a single Python process through programmatic interfaces.

Independent evaluation and human review consume generated artifacts and are not part of the generation workflow. The architecture also includes a monolithic single-generation baseline, so that the research hypotheses can be rejected as well as confirmed.

This describes the **target design**. It is documented, not implemented. The official architectural documentation is in [`docs/architecture/`](docs/architecture/overview.md):

| Document | Content |
|---|---|
| [Overview](docs/architecture/overview.md) | Overall architecture and current implementation status |
| [Components](docs/architecture/components.md) | Components, responsibilities, and dependency boundaries |
| [Contracts](docs/architecture/contracts.md) | Conceptual contracts and interface responsibilities |
| [Data flow](docs/architecture/data-flow.md) | Information flows and conversational boundaries |
| [Orchestration](docs/architecture/orchestration.md) | Central coordination and interchangeable strategies |
| [Experimental architecture](docs/architecture/experimental-architecture.md) | Benchmarking, ablation, evaluation boundary, and traceability |
| [Configuration](docs/architecture/configuration.md) | Operational configuration and research profile separation |
| [Architecture variants](docs/architecture/architecture-variants.md) | Monolithic, single-model, and multi-model variant configuration |
| [Computational budgets](docs/architecture/computational-budgets.md) | Equivalent and natural budget configuration |
| [Local inference foundation](docs/architecture/local-inference.md) | Approved Phase 03 local-only inference design, environments, dependencies, and legacy replacement |

## Planned System Capabilities

None of the capabilities in this section is currently available.

**Agents and report structure**

- A central orchestrator coordinating specialized agents for the report **introduction**, **development**, and **conclusion**.
- Agent behavior defined through reusable **Markdown-based skills**.
- Configurable report templates and multiple report types.

**Interaction and inputs**

- Stage-based conversational interactions, including requests for additional information and clarification.
- Multimodal inputs: text, audio, structured forms, and supporting documents.
- Configurable multilingual report generation.

**Models**

- Exclusively local inference with Hugging Face Transformers on PyTorch through one `LocalModelProvider`, an implementation of the existing `ModelProvider` protocol (implemented in Phase 03 with controlled inference conditions: explicit greedy and sampling parameters, validated message roles and context limits, seeds, and requested and effective parameter evidence; a single resident model with explicit release; and token and generation-duration measurements; verified only with test doubles, and functional model compatibility is unverified). Other `ModelProvider` implementations, such as remote ones, stay architecturally possible but are out of the current scope. See [local-inference.md](docs/architecture/local-inference.md).
- Single-model and multi-model execution configurations.

**Consumption and output**

- Direct use through Python programmatic interfaces and Python execution scripts. The orchestration core will not depend on HTTP servers, web frameworks, or external application interfaces.
- Report export in PDF, DOCX, and JSON formats.

**Research support**

- Systematic model benchmarking and controlled architectural ablation studies.
- Experimental model profiles.
- Experiment traceability and reproducibility.

## Experimental Scope

- **Synthetic data only.** All experiments use exclusively synthetic data. Real police data, confidential institutional information, and personal information from actual criminal investigations are excluded.
- **Independent quality evaluation.** Report-quality evaluation and human review are conducted independently of the report generation system. Technical integrity checks and execution telemetry are distinct from experimental report-quality evaluation.
- **Descriptive model profiles.** Experimental profiles characterize model performance observed through benchmarking, ablation studies, and independent evaluation. They are research artifacts, not operational configuration: they are kept in `profiles/`, separate from `config/`. They are not feedback mechanisms and do not modify model behavior during controlled experiments.

## Out of Scope

- Model training, fine-tuning, and progressive model specialization.
- Adaptive feedback mechanisms and historical behavioral model profiles.
- Integrated automated report-quality evaluation, automated adjudication, and dedicated report-review agents.
- Browser automation, including Playwright-based workflows.
- Proprietary REST APIs, HTTP servers, web frameworks, and frontend applications.
- Authentication infrastructure, user management, and production deployment.
- Processing of real police data.

## Current Repository Status

The repository contains a minimal code foundation, the [domain](docs/architecture/contracts.md#domain-contracts), [model abstraction](docs/architecture/contracts.md#model-abstraction-contracts), [agent and skill](docs/architecture/contracts.md#agent-and-skill-contracts), [orchestration](docs/architecture/contracts.md#orchestration-contracts), [input and conversation](docs/architecture/contracts.md#input-and-conversation-contracts), [configuration and experiment](docs/architecture/contracts.md#configuration-and-experiment-contracts), and [execution trace and error](docs/architecture/contracts.md#execution-trace-and-error-contracts) contracts with their tests, [draft configuration declarations](docs/architecture/configuration.md), and the [architectural documentation](docs/architecture/overview.md) for the design that follows. The documentation describes the target architecture; none of its components is implemented. The contracts are immutable data representations and interfaces with structural validation and no workflow or inference behavior.

| Component | Content |
|---|---|
| `docs/architecture/` | Architectural documentation of the target design (documentation only, no code) |
| `src/domain/` | Domain contracts: input artifacts, case facts with provenance, case context, clarification requests, conversation state, report sections and documents |
| `tests/domain/` | Pytest contract tests for the domain contracts, using synthetic data only |
| `src/contracts/models/` | Model abstraction contracts: identity, messages, requested and effective parameters, capabilities, requests, responses, usage, failures, assignments, and the synchronous provider protocol |
| `tests/contracts/models/` | Pytest contract tests for the model abstraction, using synthetic data and test-only stand-ins |
| `src/contracts/skills/` | Skill contracts: versioned identity, declared inputs, declarative definitions, and the registry protocol |
| `src/contracts/agents/` | Agent contracts: descriptors, assigned context, requests, results, failures, request-to-result validation, and the agent protocol |
| `tests/contracts/agents/`, `tests/contracts/skills/` | Pytest contract tests for the agent and skill contracts, using synthetic data and test-only implementations |
| `src/contracts/orchestration/` | Orchestration contracts: strategy identity, agent assignments, context and execution policies, plans, decisions, executions, failures, results, trace events, request-to-result validation, and the orchestrator and trace sink protocols |
| `tests/contracts/orchestration/` | Pytest contract tests for the orchestration contracts, using synthetic data and test-only implementations |
| `src/contracts/inputs/` | Input contracts: language policy, candidate observations, processing requests, results, failures, request-to-result validation, and the input processor protocol |
| `src/contracts/conversation/` | Conversation contracts: messages, history, clarification budget and termination, snapshots, requests, results, failures, progression and request-to-result validation, and the conversation handler protocol |
| `tests/contracts/inputs/`, `tests/contracts/conversation/` | Pytest contract tests for the input and conversation contracts, using synthetic data and test-only stand-ins |
| `src/contracts/configuration/` | Configuration contracts: model catalog, architecture variants, context distribution, budgets, compatibility, and conversation conditions |
| `src/contracts/experiments/` | Experiment contracts: definitions, conditions, comparisons, seeds and repetitions, synthetic dataset references, and parameter selection records |
| `tests/contracts/configuration/`, `tests/contracts/experiments/` | Pytest contract tests for the configuration and experiment contracts, using synthetic data |
| `src/contracts/errors/` | Error contracts: one structured error with origin, operation attribution, preserved component failures, and causes |
| `src/contracts/trace/` | Execution trace contracts: identity, authorized configuration, software, inference, section, agent, orchestration, and context evidence, measurements, budget assessments, artifact references, outcomes, and the execution record |
| `tests/contracts/trace/`, `tests/contracts/errors/` | Pytest contract tests for the trace and error contracts, using synthetic data |
| `tests/integration/` | Pytest cross-contract integration tests: one synthetic case composed across the public contracts, using test-only stand-ins |
| `src/models/` | Operational local model catalog (strict loading of `config/models.yaml` and exact, read-only resolution of authorized models to local Hugging Face cache snapshots) and `LocalModelProvider`, the single concrete `ModelProvider`, which imports Transformers and PyTorch only lazily inside `provider.py`. See [local-inference.md](docs/architecture/local-inference.md#local-model-catalog) |
| `tests/models/` | Pytest tests of the local model catalog, using synthetic catalogs and temporary synthetic cache directories only |
| `src/model_runner.py` | Legacy local text generation with Hugging Face causal language models; not authorized for new experimental executions (see below) |
| `src/utils.py` | Loading of the model configuration file |
| `config/models.yaml` | Operational configuration: versioned local model catalog (schema version 1) with pinned revisions; the three models are integration candidates, not the final experimental selection |
| `config/experiments/` | Draft, non-executable declarations: `controlled_benchmark.yaml` (shared conditions), `temperature_sensitivity.yaml` (explicit temperature conditions), `model_optimized_benchmark.yaml` (per-model selection, unresolved) |
| `config/architectures/`, `config/budgets/` | Draft, non-executable declarations of the architecture variants and budget modes |
| `profiles/` | Research artifacts: empty placeholder for future experimental model profiles |
| `requirements.txt` | Provisional local inference runtime (Transformers, PyTorch, PyYAML; Accelerate is not declared); candidate versions, not experimentally verified, not installed by CI |
| `requirements-dev.txt` | Development and GPU-independent testing: Pytest, pytest-asyncio, PyYAML |
| `.github/workflows/ci.yml` | Continuous integration: static validation, and contract and model tests |
| `.github/pull_request_template.md` | Standard Pull Request description |

The `config/` directory holds only the configuration needed to configure and execute the system. No profile schema or profile processing exists yet.

The operational model catalog in `src/models/` is the only authorized way to select local models. `src/model_runner.py` and `src/utils.py` are **not authorized for new experimental executions**: their direct model loading does not establish local-only execution, and they do not enforce the catalog policy. They remain unchanged and pending verified replacement and controlled retirement (CRA-43). New operational components must use the validated catalog and `LocalModelProvider`. This does not technically prevent other source paths from accessing the network.

`src/model_runner.py` and `src/utils.py` **do not constitute a multi-agent system**. They are a legacy technical reference, to be replaced under the [controlled replacement strategy](docs/architecture/local-inference.md#legacy-replacement-strategy). The contracts define data and interfaces only: they contain no agent, orchestrator or orchestration strategy, model adapter, input processor, conversation handler, audio or document extraction, trace collection, persistence, serialization, or report export.

Limitations of the current state:

- No execution workflow or command-line interface is provided.
- No orchestrator exists. Neither the deterministic nor the LLM-based strategy has been implemented or executed, and no experimental result has been produced.
- No agent definition (`AGENT.md`), skill (`SKILL.md`), loader, or registry exists. The documented [Markdown formats](docs/architecture/contracts.md#declarative-definition-formats) are not read by anything.
- The tests are the domain and contract tests, the cross-contract integration tests, the model catalog tests, and the `LocalModelProvider` tests, all on synthetic data. They run locally and in continuous integration. The contract and integration tests show only that the contracts are structurally compatible. The model tests cover the catalog loader, the snapshot resolver, and the provider against runtime test doubles, not real model loading or inference. `src/model_runner.py` and `src/utils.py` have no tests.
- The local model catalog and snapshot resolution exist ([local-inference.md](docs/architecture/local-inference.md#local-model-catalog)). `LocalModelProvider` exists with controlled inference conditions (explicit greedy and sampling parameters, message-role and native-template compatibility established per model, context-limit enforcement, seed handling, and requested and effective parameter evidence; see [local-inference.md](docs/architecture/local-inference.md#controlled-inference-conditions)). Its behavior is verified only with test doubles; reproducibility is not claimed, and real runtime behavior awaits CRA-42. It keeps at most one model resident, with explicit release, and reports input tokens, output tokens, and generation duration ([lifecycle](docs/architecture/local-inference.md#model-lifecycle), [measurements](docs/architecture/local-inference.md#inference-measurements)); loading time is not reported.
- The experiment, architecture, and budget declarations are drafts with unresolved settings. Nothing loads or executes them.
- Model loading and inference have not been validated, and compatibility between the pinned dependencies and the configured models has not been verified.

## Current Repository Structure

```text
crime-reporting-agents/
├── .github/
│   ├── workflows/
│   │   └── ci.yml
│   └── pull_request_template.md
├── .gitignore
├── LICENSE
├── README.md
├── config/
│   ├── architectures/
│   │   ├── monolithic.yaml
│   │   ├── multi_model_multi_agent.yaml
│   │   └── single_model_multi_agent.yaml
│   ├── budgets/
│   │   ├── equivalent.yaml
│   │   └── natural.yaml
│   ├── experiments/
│   │   ├── controlled_benchmark.yaml
│   │   ├── model_optimized_benchmark.yaml
│   │   └── temperature_sensitivity.yaml
│   └── models.yaml
├── docs/
│   └── architecture/
│       ├── overview.md
│       ├── components.md
│       ├── contracts.md
│       ├── data-flow.md
│       ├── orchestration.md
│       ├── experimental-architecture.md
│       ├── configuration.md
│       ├── architecture-variants.md
│       ├── computational-budgets.md
│       └── local-inference.md
├── profiles/
│   └── .gitkeep
├── requirements.txt
├── requirements-dev.txt
├── src/
│   ├── contracts/
│   │   ├── __init__.py
│   │   ├── agents/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── agent.py
│   │   │   ├── consistency.py
│   │   │   ├── context.py
│   │   │   ├── descriptor.py
│   │   │   ├── enums.py
│   │   │   ├── failures.py
│   │   │   ├── requests.py
│   │   │   └── results.py
│   │   ├── configuration/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── architecture.py
│   │   │   ├── budgets.py
│   │   │   ├── catalog.py
│   │   │   ├── compatibility.py
│   │   │   ├── consistency.py
│   │   │   ├── context.py
│   │   │   ├── conversation.py
│   │   │   └── enums.py
│   │   ├── conversation/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── clarification.py
│   │   │   ├── consistency.py
│   │   │   ├── enums.py
│   │   │   ├── failures.py
│   │   │   ├── handler.py
│   │   │   ├── history.py
│   │   │   ├── messages.py
│   │   │   ├── requests.py
│   │   │   ├── results.py
│   │   │   └── snapshot.py
│   │   ├── errors/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── consistency.py
│   │   │   ├── enums.py
│   │   │   ├── failures.py
│   │   │   └── security.py
│   │   ├── experiments/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── comparisons.py
│   │   │   ├── conditions.py
│   │   │   ├── consistency.py
│   │   │   ├── datasets.py
│   │   │   ├── definitions.py
│   │   │   ├── enums.py
│   │   │   └── repetition.py
│   │   ├── inputs/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── consistency.py
│   │   │   ├── enums.py
│   │   │   ├── failures.py
│   │   │   ├── languages.py
│   │   │   ├── observations.py
│   │   │   ├── processor.py
│   │   │   ├── requests.py
│   │   │   └── results.py
│   │   ├── orchestration/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── assignments.py
│   │   │   ├── consistency.py
│   │   │   ├── decisions.py
│   │   │   ├── descriptor.py
│   │   │   ├── enums.py
│   │   │   ├── executions.py
│   │   │   ├── failures.py
│   │   │   ├── orchestrator.py
│   │   │   ├── planning.py
│   │   │   ├── policies.py
│   │   │   ├── requests.py
│   │   │   ├── results.py
│   │   │   └── trace.py
│   │   ├── skills/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── definition.py
│   │   │   ├── enums.py
│   │   │   ├── identity.py
│   │   │   ├── inputs.py
│   │   │   └── registry.py
│   │   ├── trace/
│   │   │   ├── __init__.py
│   │   │   ├── _validation.py
│   │   │   ├── agents.py
│   │   │   ├── artifacts.py
│   │   │   ├── budgets.py
│   │   │   ├── configuration.py
│   │   │   ├── consistency.py
│   │   │   ├── context.py
│   │   │   ├── deviations.py
│   │   │   ├── enums.py
│   │   │   ├── identity.py
│   │   │   ├── inference.py
│   │   │   ├── measurements.py
│   │   │   ├── orchestration.py
│   │   │   ├── record.py
│   │   │   ├── sections.py
│   │   │   └── software.py
│   │   └── models/
│   │       ├── __init__.py
│   │       ├── _validation.py
│   │       ├── assignments.py
│   │       ├── capabilities.py
│   │       ├── enums.py
│   │       ├── failures.py
│   │       ├── identity.py
│   │       ├── messages.py
│   │       ├── parameters.py
│   │       ├── provider.py
│   │       ├── requests.py
│   │       ├── responses.py
│   │       └── usage.py
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── _validation.py
│   │   ├── artifacts.py
│   │   ├── case.py
│   │   ├── clarification.py
│   │   ├── conversation.py
│   │   ├── enums.py
│   │   ├── facts.py
│   │   ├── report.py
│   │   └── values.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── configuration.py
│   │   └── resolution.py
│   ├── model_runner.py
│   └── utils.py
└── tests/
    ├── models/
    │   ├── conftest.py
    │   ├── synthetic_models.py
    │   ├── test_boundaries.py
    │   ├── test_configuration.py
    │   ├── test_repository_catalog.py
    │   └── test_resolution.py
    ├── contracts/
    │   ├── agents/
    │   │   ├── synthetic_agents.py
    │   │   ├── test_agent_consistency.py
    │   │   ├── test_agent_context.py
    │   │   ├── test_agent_descriptor.py
    │   │   ├── test_agent_failures.py
    │   │   ├── test_agent_protocol.py
    │   │   ├── test_agent_request.py
    │   │   └── test_agent_results.py
    │   ├── configuration/
    │   │   ├── synthetic_configuration.py
    │   │   ├── test_architecture_configuration.py
    │   │   ├── test_budget_configuration.py
    │   │   ├── test_context_conversation.py
    │   │   └── test_model_catalog.py
    │   ├── conversation/
    │   │   ├── synthetic_conversation.py
    │   │   ├── test_conversation_budget.py
    │   │   ├── test_conversation_exchange.py
    │   │   ├── test_conversation_progression.py
    │   │   └── test_conversation_snapshot.py
    │   ├── errors/
    │   │   └── test_execution_errors.py
    │   ├── experiments/
    │   │   ├── synthetic_experiments.py
    │   │   ├── test_experiment_conditions.py
    │   │   └── test_experiment_definitions.py
    │   ├── inputs/
    │   │   ├── synthetic_inputs.py
    │   │   ├── test_input_requests.py
    │   │   └── test_input_results.py
    │   ├── orchestration/
    │   │   ├── synthetic_orchestration.py
    │   │   ├── test_orchestration_configuration.py
    │   │   ├── test_orchestration_consistency.py
    │   │   ├── test_orchestration_protocols.py
    │   │   ├── test_orchestration_request.py
    │   │   └── test_orchestration_results.py
    │   ├── skills/
    │   │   ├── test_skill_definition.py
    │   │   ├── test_skill_identity.py
    │   │   ├── test_skill_inputs.py
    │   │   └── test_skill_registry.py
    │   ├── trace/
    │   │   ├── synthetic_trace.py
    │   │   ├── test_trace_evidence.py
    │   │   ├── test_trace_identity.py
    │   │   ├── test_trace_inference.py
    │   │   ├── test_trace_measurements.py
    │   │   └── test_trace_record.py
    │   └── models/
    │       ├── test_assignments.py
    │       ├── test_capabilities.py
    │       ├── test_failures.py
    │       ├── test_identity.py
    │       ├── test_messages.py
    │       ├── test_parameters.py
    │       ├── test_provider.py
    │       ├── test_requests.py
    │       ├── test_responses.py
    │       └── test_usage.py
    ├── domain/
    │   ├── test_artifacts.py
    │   ├── test_case.py
    │   ├── test_clarification.py
    │   ├── test_conversation.py
    │   ├── test_facts.py
    │   ├── test_report.py
    │   └── test_values.py
    └── integration/
        ├── synthetic_integration.py
        ├── test_contract_lifecycle.py
        ├── test_error_propagation.py
        ├── test_experiment_trace.py
        ├── test_generation_contracts.py
        └── test_input_conversation.py
```

## Development Language Policy

**English is the mandatory language** for all newly created or modified development artifacts, including source code, comments, documentation, agent instructions, prompts, skills, configuration, tests, messages, logs, work items, commits, pull requests, and reports.

This requirement does not restrict:

- The language of user-provided information.
- Synthetic experimental datasets.
- Multilingual report generation and language-specific experimental configurations.
- Domain-specific terminology required by the selected report language.
- Existing source code explicitly designated for preservation without modification.

`src/model_runner.py` currently contains non-English messages and output markers. Their translation and refactoring are deferred to a later implementation phase.

## Development Workflow

The project follows a lightweight **GitHub Flow**. The `main` branch represents the reviewed and integrated project state. All development happens on short-lived branches tied to actual Jira work items; there are no long-lived `develop` or `release` branches.

These are team conventions. Documenting them here does not mean that GitHub enforces them.

### Branch Naming

```text
<type>/<jira-issue-key>-<short-description>
```

Keep the Jira issue key in uppercase and write the description in lowercase, hyphen-separated English, for example `ci/CRA-25-add-github-actions`.

| Prefix | Purpose |
|---|---|
| `feat/` | New functionality |
| `fix/` | Bug fixes |
| `refactor/` | Code restructuring |
| `chore/` | Maintenance |
| `docs/` | Documentation |
| `test/` | Testing |
| `ci/` | Continuous integration |
| `perf/` | Performance improvements |
| `experiment/` | Experimental configurations |

### Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) with a Jira reference:

```text
<type>(<scope>): <description> [CRA-N]
```

For example: `ci(github): establish continuous integration workflow [CRA-25]`.

### Pull Requests and Review

- Title Pull Requests as `[CRA-N] Short English description`.
- Complete the [Pull Request template](.github/pull_request_template.md): Jira identifiers, scope, implementation details, acceptance criteria, verification evidence, and known limitations.
- Keep each Pull Request to one coherent unit of work.
- A human must review and approve the change before it is integrated into `main`.
- **Squash and merge** is the recommended merge strategy. Give the squash commit a Conventional Commit message with its Jira reference.

The [Development Language Policy](#development-language-policy) applies to branch names, commits, Pull Requests, and all other development artifacts.

### Continuous Integration

The [Continuous Integration](.github/workflows/ci.yml) workflow runs two independent jobs, **Static Validation** and **Contract Tests**, with read-only repository access and no secrets. It is triggered by:

- Pull Requests targeting `main` (opened, synchronized, or reopened).
- Pushes to `main`.
- Manual dispatch, available once the workflow exists on the default branch.

Both jobs run on `ubuntu-24.04` with Python 3.11, a provisional validation baseline rather than the runtime requirement of the project. Checkout does not persist credentials, and the actions are pinned to commit SHAs.

#### Static Validation

The job installs only PyYAML 6.0.4.

| Check | What it verifies |
|---|---|
| Repository integrity | Essential files exist, and there is no `config/profiles/` |
| Git whitespace | The changes under review add no whitespace errors or conflict markers |
| Python compilation | Every Python file under `src/` compiles without being imported, executed, or written as bytecode; at least one must exist |
| YAML configuration | YAML files under `config/` load safely, and `config/models.yaml` is well formed |

`config/models.yaml` is validated against the versioned catalog schema (version 1): exactly the fields `schema_version`, `catalog_id`, `version`, and `models`; a non-empty `models` list whose records have exactly `name`, `provider`, `model_id`, `revision`, and `enabled`; provider `huggingface`; a `namespace/repository` model identifier; a full 40-character lowercase hexadecimal `revision`; a Boolean `enabled`; and unique aliases and model references. Anchors, aliases, merge keys, explicit tags, and ambiguous Boolean spellings (`yes`, `no`, `on`, `off`) are rejected in this file only; other `config/` files keep the safe-loading and duplicate-key checks. The check imports no project module and does not prescribe which models are listed.

#### Contract Tests

The job installs Pytest 9.1.1, its dependencies, and PyYAML 6.0.4 (needed by the model catalog loader), all pinned by hash, and none of the runtime requirements. pytest-asyncio is not installed because no test is asynchronous. Three separate steps run the suites, so each result is visible on its own in the log, and either failing fails the job:

| Step | Command |
|---|---|
| Unit and Contract Tests | `python -m pytest tests/domain tests/contracts` |
| Cross-Contract Integration Tests | `python -m pytest tests/integration` |
| Model Tests | `python -m pytest tests/models` |

The tests use synthetic data, temporary synthetic cache directories, and test-only stand-ins. They need no network, credentials, GPU, model download, model weights, or inference.

Both jobs are required status checks for `main`: **Static Validation** and **Contract Tests**. Strict up-to-date checks are enabled, so a Pull Request branch must be current with `main`. Both checks protect `main` through the repository ruleset `Protect main`. Structural contract verification and the catalog tests (these jobs) are distinct from functional model loading and from controlled functional inference on the experimental workstation, neither of which is verified yet.

A newer run for the same Pull Request cancels the previous one. Runs for pushes to `main` and manual runs are never cancelled by later runs.

Current limitations:

- The workflow runs no coverage, linting, or type checks.
- Runtime requirements are not installed and no model is loaded. A passing run does not show that `src/model_runner.py` or `src/utils.py` import or run, or that the configured models exist or are compatible.
- Passing contract tests show structural compatibility of the contracts only. They do not show that any provider, agent, orchestrator, processor, handler, collector, or exporter works, since none exists.
- The whitespace check covers only the compared range. A manual run compares the checked-out commit with its first parent.
- The profile separation check covers only the `config/profiles/` location. Experimental profiles stored elsewhere under `config/` are left to review.

### Development Environment

Development and automated testing take place on a personal computer and need only Python 3.11, a virtual environment, and `requirements-dev.txt`. They need no CUDA, GPU, model weights, Transformers, PyTorch, external service, or network access during test execution. The operating system and hardware are not assumed to match the experimental workstation. Create the ignored `.venv-dev` environment from the repository root (on Windows, activate with `.venv-dev\Scripts\activate`):

```bash
python3.11 -m venv .venv-dev
.venv-dev/bin/python -m pip install -r requirements-dev.txt
.venv-dev/bin/python -m pip check
```

`requirements-dev.txt` declares direct pins only, not a fully locked environment, so transitive versions can differ between installations. `requirements.txt` is the provisional local inference runtime and is installed only for authorized functional inference on the experimental workstation. Its versions are a candidate combination awaiting verification (CRA-42). See [local-inference.md](docs/architecture/local-inference.md#dependency-status).

### Running All Tests

All tests need only Python 3.11 or later and the packages in `requirements-dev.txt`. They do not load models or install runtime requirements. From the repository root, the three commands of the Contract Tests job are:

```bash
python -m pytest tests/domain tests/contracts
```

```bash
python -m pytest tests/integration
```

```bash
python -m pytest tests/models
```

The suites of each contract area can also be run on their own, as below.

### Running the Domain Tests

From the repository root:

```bash
python -m pytest tests/domain
```

### Running the Model Catalog Tests

The model catalog tests need PyYAML (from `requirements-dev.txt`), use only synthetic catalogs and temporary cache directories, and block network access:

```bash
python -m pytest tests/models
```

### Running the Model Contract Tests

The model contract tests have the same requirements and use no model, SDK, or network:

```bash
python -m pytest tests/contracts/models
```

### Running the Agent and Skill Contract Tests

```bash
python -m pytest tests/contracts/agents tests/contracts/skills
```

### Running the Orchestration Contract Tests

```bash
python -m pytest tests/contracts/orchestration
```

The tests use test-only stand-ins that return prebuilt synthetic results. Their inference responses are synthetic fixtures, not model executions.

### Running the Input and Conversation Contract Tests

```bash
python -m pytest tests/contracts/inputs tests/contracts/conversation
```

The tests process no input and run no conversation: their stand-ins return prebuilt synthetic results.

### Running the Configuration and Experiment Contract Tests

```bash
python -m pytest tests/contracts/configuration tests/contracts/experiments
```

The tests load no configuration file, execute no model, and run no experiment.

### Running the Trace and Error Contract Tests

```bash
python -m pytest tests/contracts/trace tests/contracts/errors
```

The tests execute no model, create no report, and persist no record.

### Running the Cross-Contract Integration Tests

```bash
python -m pytest tests/integration
```

The tests carry one synthetic case through the public contracts, from an original input artifact to the execution record, and check that each stage's evidence is accepted by the next and that contradictory or incomplete evidence is rejected or left unconfirmed. Every request, response, and record is written by hand: no input is processed, no conversation handled, no model executed, no report assembled, and no trace collected. See [contracts.md](docs/architecture/contracts.md#cross-contract-integration-tests).

### Software Validation and Experimental Evaluation

Continuous integration checks software integrity and contract compatibility only. It performs no report-quality evaluation, benchmarking, ablation studies, training, or inference. Experimental evaluation of generated reports, including their human review, is conducted independently and is separate from Pull Request review.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
