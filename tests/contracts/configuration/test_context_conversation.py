"""Contract tests for context and conversation configuration (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_configuration import AGENTS, context, conversation, multi_agent, rule

from src.contracts.configuration import ContextConfiguration, FactAccess, validate_context_policy
from src.contracts.conversation import ClarificationLimits
from src.contracts.orchestration import (
    AgentContextConstraint,
    ClarificationPolicy,
    ContextDistributionPolicy,
    FactProjection,
)
from src.domain import CaseContext, CaseFact, InformationStatus

CASE = CaseContext(
    "case-1",
    "synthetic_report",
    0,
    facts=(
        CaseFact("fact-1", "synthetic_location", InformationStatus.UNKNOWN),
        CaseFact("fact-2", "synthetic_time", InformationStatus.UNKNOWN),
    ),
)

SELECTIVE = ContextConfiguration(
    (
        rule(
            "introduction",
            fact_access=FactAccess.SELECTED_KEYS,
            fact_keys=("synthetic_time", "synthetic_absent"),
        ),
        rule("development"),
        rule(
            "conclusion",
            fact_access=FactAccess.SELECTED_KEYS,
            previous_section_sources=("introduction", "development"),
        ),
    )
)


def constraint(agent_id, fact_ids, sources=(), projection=FactProjection.FIXED):
    return AgentContextConstraint(agent_id, fact_ids, projection, sources)


def resolved(**changes):
    values = {
        "introduction": constraint("introduction", ("fact-2",)),
        "development": constraint("development", ("fact-1", "fact-2")),
        "conclusion": constraint("conclusion", (), ("introduction", "development")),
    }
    values.update(changes)
    return ContextDistributionPolicy(tuple(values.values()))


def test_full_selective_and_sequential_access_are_declared_independently():
    configured = multi_agent(context=SELECTIVE)
    assert configured.unresolved() == ()
    assert configured.context.rule_for("development").fact_access is FactAccess.ALL_FACTS
    last = configured.context.rule_for("conclusion")
    assert last.fact_keys == () and last.previous_section_sources == AGENTS[:2]
    full_and_sequential = rule("development", previous_section_sources=("introduction",))
    assert full_and_sequential.fact_access is FactAccess.ALL_FACTS


def test_invalid_context_declarations_are_rejected():
    with pytest.raises(ValueError, match="must not list fact_keys"):
        rule("introduction", fact_keys=("synthetic_time",))
    with pytest.raises(ValueError, match="own previous sections"):
        rule("introduction", previous_section_sources=("introduction",))
    with pytest.raises(ValueError, match="duplicate"):
        context("introduction", "introduction")
    with pytest.raises(ValueError, match="undeclared agent"):
        multi_agent(context=context("introduction", "ghost"))
    with pytest.raises(ValueError, match="undeclared sources"):
        multi_agent(
            context=ContextConfiguration(
                (rule("introduction", previous_section_sources=("ghost",)),)
            )
        )


def test_a_missing_rule_is_reported_as_open():
    partial = multi_agent(context=context("introduction"))
    assert partial.unresolved() == ("context.development", "context.conclusion")


def test_a_case_policy_matching_the_declaration_passes():
    validate_context_policy(SELECTIVE, CASE, resolved())


@pytest.mark.parametrize(
    "change, message",
    [
        ({"introduction": constraint("introduction", ("fact-1", "fact-2"))}, "facts of"),
        ({"development": constraint("development", ("fact-1",))}, "facts of"),
        ({"conclusion": constraint("conclusion", ("fact-1",), AGENTS[:2])}, "facts of"),
        (
            {"introduction": constraint("introduction", ("fact-2",), ("development",))},
            "section sources",
        ),
        (
            {
                "introduction": constraint(
                    "introduction", ("fact-2",), projection=FactProjection.SUBSET
                )
            },
            "fact projection",
        ),
    ],
)
def test_a_case_policy_may_not_widen_or_change_the_declaration(change, message):
    with pytest.raises(ValueError, match=message):
        validate_context_policy(SELECTIVE, CASE, resolved(**change))


def test_a_case_policy_covers_exactly_the_declared_consumers():
    with pytest.raises(ValueError, match="different consumers"):
        validate_context_policy(context("introduction"), CASE, resolved())


def test_languages_interactivity_and_clarification_are_explicit():
    configured = conversation(
        interactive=True,
        clarification_limits=ClarificationLimits(2),
        clarification_policy=ClarificationPolicy.WAIT_FOR_CLARIFICATION,
    )
    assert configured.language_policy.accepted_input_languages == ("es", "en")
    assert configured.language_policy.report_language == "en"
    assert configured.clarification_limits.max_questions == 2
    with pytest.raises(FrozenInstanceError):
        configured.interactive = False


def test_a_non_interactive_condition_allows_no_question():
    with pytest.raises(ValueError, match="no clarification question"):
        conversation(clarification_limits=ClarificationLimits(1))
    with pytest.raises(TypeError):
        conversation(interactive=0)
