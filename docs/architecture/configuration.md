# Configuration and Research Profiles

This document defines the separation between operational configuration and research profiles. See [overview.md](overview.md#status-terminology) for status terminology.

## Two Separate Locations

| Location | Holds | Nature |
|---|---|---|
| `config/` | Operational configuration | Controls how the system is set up and executed. |
| `profiles/` | Research profiles | Describes what was observed in experiments. |

The two are physically separate directories at the repository root. Nothing in `profiles/` is read as configuration, and nothing in `config/` stores observations.

## `config/` — Operational Configuration

**Implemented today:** `config/models.yaml` is the versioned local model catalog (schema version 1) with pinned model revisions. It is loaded and validated by `src.models.load_model_catalog` into the existing `ModelCatalog` contracts; see [local-inference.md](local-inference.md#local-model-catalog) for the schema, the validation rules, and snapshot resolution. The three models are integration candidates, not the final experimental selection. The legacy `src/utils.py` loader still reads the same file, but it applies no operational catalog validation and is not authorized for new experimental executions.

The file keeps the `models`, `name`, `provider`, `model_id`, and `enabled` fields of the earlier structure and adds `schema_version`, `catalog_id`, `version`, and a per-model `revision`. The file contains no filesystem path: the local cache root is supplied explicitly by the caller. Any change to the catalog contents requires an explicitly updated `version`.

| Location | Content | Read by |
|---|---|---|
| `config/models.yaml` | Versioned local model catalog | `src/models/` (operational); `src/utils.py` (legacy, unvalidated) |
| `config/experiments/` | [Preliminary experimental configurations](#preliminary-experimental-configurations) | Nothing |
| `config/architectures/` | Draft declaration of each [architecture variant](architecture-variants.md) | Nothing |
| `config/budgets/` | Draft [equivalent and natural budgets](computational-budgets.md) | Nothing |

The [configuration and experiment contracts](contracts.md#configuration-and-experiment-contracts) define the structure of operational configuration:

| Area | Contract |
|---|---|
| Available models | `ModelCatalog` |
| Model assignments and inference parameters | `ModelAssignment` per consumer |
| Skill assignments | `AgentAssignment.skills` with `SkillMode` |
| Architecture variant, orchestration, context | `ArchitectureConfiguration` |
| Computational budget | `BudgetConfiguration` |
| Languages and clarification | `ConversationConditions` |
| Parameter compatibility and overrides | `CompatibilityPolicy` |

The contracts are constructed in Python. No loader reads declarative files into them, and no reference resolution, inheritance, or parameter merging exists.

### Properties

- **Explicit.** Every condition of a run is set by configuration. See [experimental-architecture.md](experimental-architecture.md#explicit-configurability).
- **Free of secrets in records.** Credentials a provider needs are supplied through the environment or local, ignored configuration and never appear in execution records. The repository's ignore rules already exclude local overrides and credential files.
- **Independent of profiles.** Configuration and experiment contracts do not import, read, or resolve research profiles.
- **Versioned and immutable.** Changing a condition means declaring a new version.

### Preliminary Experimental Configurations

Status: **Draft declarations**. Each file declares `schema_version: 1` and `configuration_status: draft`, and refers to models by their aliases in `config/models.yaml`.

| File | Experiment | Purpose |
|---|---|---|
| `config/experiments/controlled_benchmark.yaml` | Controlled Benchmark | Compare models under shared inference conditions, with no model-specific overrides. |
| `config/experiments/temperature_sensitivity.yaml` | Temperature Sensitivity | Observe the effect of explicit conditions at levels 0.0 (greedy), 0.3, 0.6, and 0.9. |
| `config/experiments/model_optimized_benchmark.yaml` | Model-Optimized Benchmark | Compare models after individual parameter selection with equal search budgets, selecting on validation data and evaluating on separate test data. |

All three declare that unsupported parameters fail and that silent adjustments are prohibited.

A syntactically valid file is **not** an executable experimental condition. The numeric values are candidates pending a pilot study. Still unresolved: final model selection and revisions, output-token budgets, seed sets and repetition counts, temperature candidates, the optimization objective metric and trial budget, selected parameters, dataset identities and split definitions, and the choice of architecture variant.

There is no loader, condition expansion, parameter merging, optimizer, or experiment script.

Override policy, completeness, and compatibility are defined by the [contracts](contracts.md#configuration-and-experiment-contracts). The `compatibility` block of these drafts corresponds to `CompatibilityPolicy`, and `execution.seeds` and `execution.repetitions_per_seed` to `RepetitionPolicy`. In the model-optimized draft, `optimization.method` and `optimization.objective_metric` correspond to `ParameterSelection.search_method` and `objective_metric`. The drafts predate the contracts and do not state a seed application rule, architecture, or budget, so none of them is a complete condition. `temperature_level` is a conceptual level: the greedy reference is expressed through actual parameters (`do_sample: false`), not as a provider temperature of zero.

## `profiles/` — Research Profiles

**Implemented today:** the directory exists as an empty placeholder (`profiles/.gitkeep`). No profile schema or profile processing exists.

**Planned:** research profiles are descriptive research artifacts derived from experimental observations. A profile may eventually document:

- Model identity and revision.
- Experimental conditions.
- Agent assignments.
- Observed performance.
- Evaluation references.
- Known limitations.

### Rules

- Profiles are descriptive. They record what was observed under specific conditions, and every finding stays attached to those conditions.
- Profiles do **not** automatically influence model selection.
- Profiles do **not** alter controlled experimental conditions.
- Profiles are not a feedback mechanism and are not read by the generation workflow.
- There is no adaptive selection based on profiles.

Profile schemas and processing are not defined in this documentation.

## Direction of Influence

```mermaid
flowchart LR
    CFG["config/<br/>operational configuration"]
    RUN["Experimental execution<br/>and generation"]
    REC["Execution records"]
    EVAL["Independent evaluation<br/>and human review"]
    PROF["profiles/<br/>research profiles"]

    CFG -->|"controls"| RUN
    RUN -.->|"emits"| REC
    REC --> EVAL
    EVAL --> PROF
```

There is no arrow from `profiles/` to `config/` or to execution. Changing a configuration is a deliberate, explicit act by a researcher; it is not an effect of a profile.

## Related Documents

- [components.md](components.md) — which components consume configuration.
- [experimental-architecture.md](experimental-architecture.md) — how configuration defines experimental conditions.
- [architecture-variants.md](architecture-variants.md) — variant configuration.
- [computational-budgets.md](computational-budgets.md) — budget configuration.
