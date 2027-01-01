"""Offline contract tests for the checkpoint 1 adapter."""

from unittest.mock import Mock, patch

import pytest
from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import TerminationReason
from tau2.data_model.tasks import Task, UserScenario
from tau2.domains.retail.environment import get_environment
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry
from tau2.runner import build_agent
from tau2.user.user_simulator_base import STOP, HalfDuplexUser, UserState

from retail_agent.agent import AGENT_NAME, RetailAgent, create_agent, register_agent
from retail_agent.state import WorkflowState


@pytest.fixture
def agent():
    return RetailAgent(tools=[], domain_policy="Public policy")


@pytest.fixture
def registered():
    # Restore the process-wide registry even when a test fails.
    with patch.dict(registry._agent_factories):
        register_agent()
        yield AGENT_NAME


@pytest.fixture
def task():
    return Task(
        id="adapter-smoke",
        user_scenario=UserScenario(instructions="PRIVATE_SCENARIO_MARKER"),
    )


def test_agent_is_half_duplex_agent(agent):
    assert isinstance(agent, HalfDuplexAgent)


def test_agent_factory_registration(registered):
    register_agent()
    assert registry.get_agent_factory(registered) is create_agent
    env = get_environment()
    agent = build_agent(registered, env)
    assert isinstance(agent, RetailAgent)
    assert agent.domain_policy == env.get_policy()
    assert {t.name for t in agent.tools} == {t.name for t in env.get_tools()}


def test_registration_preserves_conflicting_factory():
    other = Mock()
    with patch.dict(registry._agent_factories, {AGENT_NAME: other}):
        with pytest.raises(ValueError, match="already registered"):
            register_agent()
        assert registry.get_agent_factory(AGENT_NAME) is other


def test_factory_discards_privileged_task(task):
    agent = create_agent(tools=[], domain_policy="Public policy", task=task)
    assert vars(agent) == {
        "tools": [],
        "domain_policy": "Public policy",
        "intent_handling": "intent-legacy",
    }
    reply, state = agent.generate_next_message(
        UserMessage.text("Please cancel my order."), agent.get_init_state()
    )
    assert "PRIVATE_SCENARIO_MARKER" not in state.model_dump_json()
    assert "PRIVATE_SCENARIO_MARKER" not in reply.content


def test_initial_state_defaults(agent):
    state = agent.get_init_state()
    assert isinstance(state, WorkflowState)
    assert state.stage == "identify"
    assert state.status == "initialized"
    assert state.step_count == 0
    assert state.conversation_history == []
    assert state.tool_call_history == []


def test_initial_states_are_independent(agent):
    first, second = agent.get_init_state(), agent.get_init_state()
    agent.generate_next_message(UserMessage.text("Hello"), first)
    assert second.conversation_history == []
    assert first.tool_call_history is not second.tool_call_history
    assert second.status == "initialized"


def test_initial_history_preserved(agent):
    greeting = AssistantMessage.text("Hello")
    call = AssistantMessage(
        role="assistant",
        tool_calls=[ToolCall(id="lookup", name="find_user_id_by_email", arguments={})],
    )
    result = ToolMessage(role="tool", id="lookup", content="synthetic-user")
    history = [greeting, call, result]
    state = agent.get_init_state(history)
    assert state.conversation_history == [greeting]
    assert state.tool_call_history == [call, result]
    greeting.content = "Changed outside the workflow"
    assert state.conversation_history[0].content == "Hello"


def test_customer_message_processed_once(agent):
    greeting = AssistantMessage.text("Hello")
    incoming = UserMessage.text("Please cancel my order.")
    reply, state = agent.generate_next_message(
        incoming, agent.get_init_state([greeting])
    )
    assert state.conversation_history == [greeting, incoming, reply]
    assert state.status == "active"
    assert state.step_count == 1


def test_agent_returns_single_text_message(agent):
    reply, _ = agent.generate_next_message(
        UserMessage.text("Hi"), agent.get_init_state()
    )
    assert isinstance(reply, AssistantMessage)
    assert reply.role == "assistant"
    assert reply.content.strip()
    assert reply.tool_calls is None
    assert not agent.is_stop(reply)


def test_agent_does_not_dispatch_tools():
    tool = Mock(side_effect=AssertionError("The adapter must not dispatch tools"))
    agent = RetailAgent(tools=[tool], domain_policy="Public policy")
    reply, state = agent.generate_next_message(
        UserMessage.text("Cancel my order now."), agent.get_init_state()
    )
    tool.assert_not_called()
    assert reply.tool_calls is None
    assert state.tool_call_history == []


@pytest.mark.parametrize("multiple", [False, True])
def test_unexpected_results_stay_private(agent, multiple):
    results = [ToolMessage(role="tool", id="a", content="PRIVATE_RESULT")]
    if multiple:
        results.append(ToolMessage(role="tool", id="b", content="error", error=True))
        message = MultiToolMessage(role="tool", tool_messages=results)
    else:
        message = results[0]
    reply, state = agent.generate_next_message(message, agent.get_init_state())
    assert state.tool_call_history == results
    assert state.conversation_history == [reply]
    assert "PRIVATE_RESULT" not in reply.content
    assert reply.tool_calls is None


class ScriptedCustomer(HalfDuplexUser[UserState]):
    def get_init_state(self, message_history=None):
        return UserState(system_messages=[], messages=message_history or [])

    def generate_next_message(self, message, state):
        text = "Please cancel my order." if not state.messages else STOP
        response = UserMessage.text(text, cost=0.0)
        state.messages.extend([message, response])
        return response, state


def test_offline_tau2_interaction(registered, task):
    env = get_environment()
    before = env.get_db_hash()
    with (
        patch("tau2.utils.llm_utils.completion", side_effect=AssertionError) as model,
        patch.object(env, "get_response", side_effect=AssertionError) as dispatch,
    ):
        runner = Orchestrator(
            domain="retail",
            agent=build_agent(registered, env, task=task),
            user=ScriptedCustomer(),
            environment=env,
            task=task,
            max_steps=4,
            validate_communication=True,
        )
        simulation = runner.run()
    model.assert_not_called()
    dispatch.assert_not_called()
    assert env.get_db_hash() == before
    assert simulation.termination_reason == TerminationReason.USER_STOP
    greeting, request, reply, stop = simulation.messages
    assert greeting.role == "assistant"
    assert request.content == "Please cancel my order."
    assert "email" in reply.content and "ZIP" in reply.content
    assert reply.tool_calls is None
    assert stop.content == STOP
    assert runner.agent_state.conversation_history == [greeting, request, reply]
    assert runner.agent_state.tool_call_history == []
