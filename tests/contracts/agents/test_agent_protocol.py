"""Protocol tests with a test-only agent: no model, provider or inference."""

from src.contracts.agents import (
    Agent,
    AgentOutcome,
    AgentRequest,
    AgentResult,
    validate_agent_result,
)
from src.domain import ReportSection
from synthetic_agents import context, descriptor, request, response


class CannedAgent:
    """Returns fixed synthetic text. It does not inherit from the protocol."""

    def execute(self, request: AgentRequest) -> AgentResult:
        return AgentResult(
            request_id=request.request_id,
            agent_id=request.agent.agent_id,
            agent_version=request.agent.version,
            outcome=AgentOutcome.SUCCESS,
            section=ReportSection(
                f"section-{request.agent.agent_id}",
                request.agent.section_type,
                "Synthetic narrative.",
            ),
            used_skills=tuple(skill.reference for skill in request.skills),
            # A synthetic record standing in for a model call; none is made.
            inference_responses=(
                response(
                    model=request.model_assignment.model,
                    parameters=request.model_assignment.parameters,
                ),
            ),
            failure=None,
        )


def run(agent: Agent, item: AgentRequest) -> AgentResult:
    result = agent.execute(item)
    validate_agent_result(item, result)
    return result


def test_one_interface_serves_different_agent_definitions():
    agent: Agent = CannedAgent()
    base = request()
    for name in ("introduction", "development", "conclusion"):
        item = request(
            agent=descriptor(agent_id=name, section_type=name),
            context=context(),
            model_assignment=type(base.model_assignment)(
                name, base.model_assignment.model, base.model_assignment.parameters
            ),
        )
        assert run(agent, item).section.section_type == name


def test_skill_identity_and_version_reach_the_result():
    result = run(CannedAgent(), request())
    assert [(r.skill_id, r.version) for r in result.used_skills] == [
        ("skill_one", "1.0.0"),
        ("skill_two", "1.0.0"),
        ("skill_three", "1.0.0"),
    ]
