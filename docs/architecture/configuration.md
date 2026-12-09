# Configuration and Research Profiles

This document defines the separation between operational configuration and research profiles. See [overview.md](overview.md#status-terminology) for status terminology.

## Two Separate Locations

| Location | Holds | Nature |
|---|---|---|
| `config/` | Operational configuration | Controls how the system is set up and executed. |
| `profiles/` | Research profiles | Describes what was observed in experiments. |

The two are physically separate directories at the repository root. Nothing in `profiles/` is read as configuration, and nothing in `config/` stores observations.

## `config/` — Operational Configuration

**Implemented today:** `config/models.yaml`, an initial list of models. It is not the final experimental selection. It is read by `src/utils.py`, which is unchanged by this work.

`config/experiments/` holds [preliminary experimental configurations](#preliminary-experimental-configurations), which nothing reads.

**Planned:** the operational configuration is expected to define, in later work:

| Area | Content |
|---|---|
| Available models | The models that can be used. |
| Agent-model assignments | Which model serves each agent, including single-model and multi-model arrangements. |
| Inference parameters | Requested parameters for each assignment. |
| Skill assignments | Which skills each agent receives. |
| Orchestration strategies | Which strategy coordinates generation. |
| Language configuration | Input and report languages. |

Configuration contracts are scheduled for Phase 02. No loader beyond `src/utils.py` exists, and no schema is fixed here.

### Properties

- **Explicit.** Every condition of a run is set by configuration. See [experimental-architecture.md](experimental-architecture.md#explicit-configurability).
- **Free of secrets in records.** Credentials a provider needs are supplied through the environment or local, ignored configuration and never appear in execution records. The repository's ignore rules already exclude local overrides and credential files.
- **Independent of profiles.** Configuration contracts do not depend on research profiles.

### Preliminary Experimental Configurations

Status: **Draft declarations**. Each file declares `schema_version: 1` and `configuration_status: draft`, and refers to models by their aliases in `config/models.yaml`.

| File | Experiment | Purpose |
|---|---|---|
| `config/experiments/controlled_benchmark.yaml` | Controlled Benchmark | Compare models under shared inference conditions, with no model-specific overrides. |
| `config/experiments/temperature_sensitivity.yaml` | Temperature Sensitivity | Observe the effect of explicit conditions at levels 0.0 (greedy), 0.3, 0.6, and 0.9. |
| `config/experiments/model_optimized_benchmark.yaml` | Model-Optimized Benchmark | Compare models after individual parameter selection with equal search budgets, selecting on validation data and evaluating on separate test data. |

All three declare that unsupported parameters fail and that silent adjustments are prohibited.

A syntactically valid file is **not** an executable experimental condition. The numeric values are candidates pending a pilot study. Still unresolved: final model selection and revisions, output-token budgets, seed sets and repetition counts, temperature candidates, the optimization objective metric and trial budget, selected parameters, dataset identities and split definitions, and architecture variants.

There is no loader, condition expansion, parameter merging, optimizer, or experiment script. The final configuration schema, condition resolution, override policy, completeness checks, and compatibility policy are defined by a later work item (CRA-33).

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
