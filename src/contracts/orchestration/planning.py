"""Explicit execution steps and fixed plans.

Nothing here generates a plan, schedules steps or transitions state.
"""

from dataclasses import dataclass

from ._validation import freeze_identifiers, freeze_instances, require_identifier, require_unique


@dataclass(frozen=True)
class OrchestrationStep:
    """One explicit agent execution step.

    The step states exactly what its execution receives: these facts and these
    earlier sections, in this order. Section identifiers are references only;
    they must resolve to sections actually produced by earlier executions when
    the step executes, which is checked against the result.

    Attributes:
        step_id: Externally assigned identifier.
        agent_id: The agent to execute.
        fact_ids: Assigned case facts in order; may be empty.
        previous_section_ids: Earlier sections in order; may be empty.
    """

    step_id: str
    agent_id: str
    fact_ids: tuple[str, ...]
    previous_section_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_identifier(self.step_id, "step_id")
        require_identifier(self.agent_id, "agent_id")
        object.__setattr__(self, "fact_ids", freeze_identifiers(self.fact_ids, "fact_ids"))
        object.__setattr__(
            self,
            "previous_section_ids",
            freeze_identifiers(self.previous_section_ids, "previous_section_ids"),
        )


@dataclass(frozen=True)
class OrchestrationPlan:
    """A fixed, ordered sequence of steps.

    When supplied with a request, the executed steps must be a prefix of the
    plan in the declared order; nothing may be reordered or replaced.

    Attributes:
        steps: At least one step, with unique step and agent identifiers.
    """

    steps: tuple[OrchestrationStep, ...]

    def __post_init__(self) -> None:
        steps = freeze_instances(self.steps, OrchestrationStep, "steps")
        if not steps:
            raise ValueError("a plan must contain at least one step")
        require_unique([step.step_id for step in steps], "step identifiers")
        require_unique([step.agent_id for step in steps], "planned agent identifiers")
        object.__setattr__(self, "steps", steps)
