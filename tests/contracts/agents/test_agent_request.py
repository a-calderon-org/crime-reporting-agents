"""Contract tests for agent requests and skill ablation (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.models import ModelAssignment
from synthetic_agents import MODEL, PARAMETERS, SKILLS, request, skill


@pytest.mark.parametrize("skills", [(), SKILLS[:1], SKILLS, SKILLS[::-1]])
def test_zero_one_or_several_ordered_skills(skills):
    assert request(skills=skills).skills == skills


def test_ablation_changes_only_the_skills():
    with_skills, without = request(), request(skills=())
    for name in ("agent", "context", "model_assignment", "language", "instructions"):
        assert getattr(with_skills, name) == getattr(without, name)
    assert without.skills == ()


def test_no_skill_is_added_by_default():
    with pytest.raises(TypeError):
        type(request())(
            "r", "run", request().agent, request().context, request().model_assignment
        )


def test_instructions_language_and_parameters_are_preserved():
    item = request(instructions="  Keep this exactly.\n\n")
    assert item.instructions == "  Keep this exactly.\n\n"
    assert item.language == "en"
    assert item.model_assignment.parameters is PARAMETERS


def test_the_assignment_must_belong_to_the_agent():
    with pytest.raises(ValueError, match="consumer_id"):
        request(model_assignment=ModelAssignment("other_agent", MODEL, PARAMETERS))


@pytest.mark.parametrize(
    "skills",
    [
        (skill("same", "1.0.0"), skill("same", "1.0.0")),
        (skill("same", "1.0.0"), skill("same", "2.0.0")),
    ],
)
def test_one_version_per_skill(skills):
    with pytest.raises(ValueError, match="duplicate"):
        request(skills=skills)


@pytest.mark.parametrize(
    "changes", [{"request_id": ""}, {"run_id": ""}, {"language": ""}, {"instructions": "  "}]
)
def test_blank_values_are_rejected(changes):
    with pytest.raises(ValueError):
        request(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"agent": "example_agent"},
        {"context": None},
        {"model_assignment": MODEL},
        {"skills": None},
        {"skills": (SKILLS[0].reference,)},
        {"instructions": None},
    ],
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        request(**changes)


def test_requests_are_immutable_and_copy_the_skill_list():
    skills = list(SKILLS)
    item = request(skills=skills)
    skills.clear()
    assert item.skills == SKILLS
    with pytest.raises(FrozenInstanceError):
        item.language = "es"
    hash(item)
