# Experimental Architecture

This document describes the architectural support required for benchmarking and controlled ablation studies, the boundary around independent evaluation, and the traceability of runs. The experiment infrastructure is **Planned**: no runner, dataset, metric, or evaluator exists today. What exists are the [configuration and experiment contracts](contracts.md#configuration-and-experiment-contracts), which declare conditions, draft declarations in `config/`, and the contracts they build on. Nothing executes a condition. See [overview.md](overview.md#status-terminology) for status terminology.

All experimental data is synthetic. Real police data, confidential institutional information, and personal information from actual criminal investigations are excluded.

## Experimental Aims

The architecture lets researchers separate the effects of:

- Model selection.
- Agent decomposition.
- Skills.
- Orchestration strategy.
- Context distribution.
- Computational budget.

It supports findings that confirm or reject the research hypotheses. A monolithic baseline is part of the design, and multi-agent generation is not assumed to be superior.

## Experimental Configurations

Each configuration is an explicit set of conditions. The following are supported by the architecture.

| Configuration | Description |
|---|---|
| Monolithic single-generation baseline | One model generates the whole report in a single generation, without agent decomposition. |
| Single-model multi-agent | The same model serves all agents. |
| Multi-model multi-agent | Different models are assigned to different agents. |
| Skills enabled or disabled | Agents run with or without their assigned skills. |
| Deterministic versus LLM-based orchestration | The orchestration strategy is varied. See [orchestration.md](orchestration.md). |
| Context distribution strategies | The way case context is divided and given to agents is varied. |

These are independent factors. A researcher changes one while holding the others fixed, or varies several in a planned design. See [architecture-variants.md](architecture-variants.md).

### Experiment Definitions

An `ExperimentDefinition` lists explicit conditions and comparisons. It expands no matrix and plans no execution.

- **Comparisons are honest about what varies.** A `ComparisonDeclaration` names its `ExperimentalFactor` values. Once its conditions are ready, they must be exactly the ones that differ.
- **Seeds.** `RepetitionPolicy` lists experiment-level seeds and a positive repetition count. `SeedApplication` states whether a seed is only a run label or is passed unchanged as the inference seed of the report-generation consumers or of all model consumers. No per-consumer seed is derived, and a consumer in scope may not also state its own seed.
- **Datasets** are identifiers of synthetic data. No dataset exists.

### Named Benchmark Experiments

| Experiment | Inference conditions |
|---|---|
| Controlled Benchmark | One common set for all models. |
| Temperature Sensitivity | Explicit conditions: a greedy decoding reference and sampling at temperatures 0.3, 0.6, and 0.9. |
| Model-Optimized Benchmark | Parameters selected per model with equivalent budgets on validation data, frozen before evaluation on held-out test data. |

Their declarations are drafts; see [configuration.md](configuration.md#preliminary-experimental-configurations).

### Parameter Override Policy

`CompatibilityPolicy.model_overrides` states whether parameters may differ because of the model. Unsupported parameters fail, and silent adjustment cannot be configured.

Three things are distinct:

| Case | Needs |
|---|---|
| Roles request different parameters, on one model or several | Nothing beyond stating them |
| Parameters differ between compared conditions | `INFERENCE_PARAMETERS` declared as a varied factor |
| Parameters are chosen per model | `model_overrides: true` and a `ParameterSelection` |

**Controlled comparisons** (`model_overrides: false`):

- Corresponding roles (the same agent and section type) keep their requested parameters when their model is substituted. A new agent version does not change the correspondence.
- Every model assignment of the same roles receives the same parameter sets, so a crossed model-by-temperature design is valid and a setting tied to one model is not.
- The rule applies among all compared conditions without overrides, also when others in the comparison have them.
- The coordination model keeps its own explicit parameters.

Illustrative values, not defaults: introduction, development, and conclusion may limit output to 500, 2000, and 500 tokens. Moving all three from one model to another keeps those limits; raising the development limit to 3000 at the same time is rejected.

This is checked between the conditions of a declared comparison, once all are ready. A single condition shows no dependence on the model. Where decompositions differ, no role correspondence is assumed; the differences are declared as factors.

**Model-optimized comparisons** (`model_overrides: true`) are a separate study. Parameters are authorized by the researcher and recorded in `ParameterSelection`: the search method and objective metric identifiers, selection on a validation split with an equal trial budget per model, and values frozen before evaluation on a held-out test split. A different method or objective is a `PARAMETER_POLICY` difference. The assignments carry the final requested values. No metric is defined, and nothing searches or merges parameters.

### Computational Budget Comparisons

The architecture supports two kinds of comparison:

- **Equivalent computational budget.** Configurations are compared at a matched budget, so that differences are not explained by one configuration using more computation. A budget is expressed through quantities that the execution record captures, such as the number of generations and available token usage.
- **Natural execution configuration.** Each configuration runs as it naturally would, and its resource consumption is observed and recorded.

The monolithic baseline takes part in both comparisons. An equivalent-budget comparison matches the selected dimensions and declares any other configured budget difference as a factor. Budget declarations are described in [computational-budgets.md](computational-budgets.md).

## Experimental Flow

```mermaid
flowchart TD
    DEF["Experiment definition<br/>(explicit configuration)"]
    CASES["Synthetic cases"]
    RUN["Experimental execution"]
    GEN["Generation workflow<br/>(orchestrator, agents, model provider)"]
    REC["Execution records"]
    ART["Generated report artifacts"]
    EVAL["Independent evaluation<br/>and human review"]
    PROF["Research profiles<br/>(descriptive)"]

    DEF --> RUN
    CASES --> RUN
    RUN --> GEN
    GEN --> ART
    GEN -.->|"emits"| REC
    REC --> EVAL
    ART --> EVAL
    EVAL --> PROF
```

Information flows one way. Evaluation outputs and research profiles do not return to the experiment definition or to the generation workflow.

## Explicit Configurability

- Every experimental condition is set by explicit configuration. There are no implicit defaults that change a condition.
- A run is fully described by its configuration plus the record of what executed. Together they are enough to attribute a result to its conditions.
- Experimental execution selects the architecture variant, the model assignments, the skill assignments, the orchestration strategy, and the context distribution strategy only through that configuration.
- Conditions are not altered during a run, and not adjusted between runs by anything the system observed.

## Independent Evaluation Boundary

Evaluation and human review are independent of report generation.

- Evaluation and human review consume generated artifacts and execution records after the fact.
- Generation components do not depend on evaluation results, and evaluation is not part of the generation workflow.
- Evaluation does not run inside an orchestrated report-generation run.

The architecture **excludes**:

- Automated report-quality evaluator agents within the generation workflow.
- Automatic report adjudication.
- Evaluation-driven automatic correction loops.
- Adaptive model selection based on previous evaluation results.
- Automated training or fine-tuning.
- Feedback-driven optimization during controlled trials.

The following are **permitted** architectural responsibilities and remain distinct from report-quality evaluation:

| Responsibility | Nature |
|---|---|
| Deterministic software integrity validation | Checks that software and data structures are well formed. |
| Execution tracing | Records what ran and under which conditions. |
| Conversational clarification | Asks for missing case information during input collection. |

Metrics, datasets, evaluation procedures, and statistical analysis are not defined here.

## Traceability

Each run produces an execution record. The record is the means by which a result is tied to the conditions that produced it.

### Content of an Execution Record

| Information | Purpose |
|---|---|
| Run identifier | Uniquely identifies the run. |
| Dataset and case references | Identifies the synthetic cases used. |
| Architecture variant | Identifies which configuration from [Experimental Configurations](#experimental-configurations) ran. |
| Software version or Git commit | Identifies the code that ran. |
| Model identifiers and revisions | Identify the exact models used. |
| Agent-model assignments | Show which model served which agent. |
| Requested and effective inference parameters | Show what was asked and what was applied. |
| Skill identifiers and versions | Show which skills were active. |
| Context configuration | Shows how context was distributed. |
| Observable execution duration | Records time spent. |
| Available token usage | Records consumption where the provider reports it. |
| Execution failures | Records structured failures and their origin. |
| References to generated artifacts | Link the run to its outputs. |

### Rules

- **Unavailable measurements are explicit.** If duration or token usage cannot be observed, the record says it is unavailable. It does not carry a fabricated or silently estimated value.
- **No secrets.** Records contain no credentials, API keys, authentication tokens, or operational secrets.
- **One-way emission.** Generation components write records. They do not read records back to alter behavior.

The record is implemented as a contract: see [execution trace and error contracts](contracts.md#execution-trace-and-error-contracts). It separates the authorized conditions from what was requested, what took effect, what deviated, and what is unavailable, and it keeps metadata rather than prompts or generated text. Inference is attributed to report generation, coordination, input processing, or conversation handling, so end-to-end resources can be distinguished from the generation scope that budgets limit. Token totals may rest on per-call measurements or on independent aggregates. Technical success establishes that every required section was produced; it is not experimental compliance, so analyses must also examine deviations, unavailable evidence, and budget assessments, where a token limit stays unconfirmed when the measurement scope is unknown. Nothing collects or stores records yet.

### Future Storage Organization

Status: **Planned: later phases**. Nothing below is implemented.

```text
results/<experiment_id>/<condition_id>/<run_id>/
```

- A successful run with one selected export format holds the report document and `metadata.json`.
- A failed run keeps its metadata even without a report document; a partial run may keep the outputs it has.
- An experiment-level `index.jsonl` may be derived from the run records. It is never a second authoritative source of their metadata.

The contracts do not depend on this layout or on any storage backend: no path is an execution identity, and artifact references are logical names.

## Research Artifacts

Descriptive research profiles are research artifacts derived from observations. They are kept in `profiles/`, separate from operational configuration. They are not an input to model selection or to any experimental condition. See [configuration.md](configuration.md).
