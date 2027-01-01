"""Run the cancellation agent with mocked model replies and offline retail tools."""

import json
from unittest.mock import Mock, patch

import httpx
import litellm
import pytest
from pydantic import SecretStr
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
from tau2.data_model.simulation import TerminationReason
from tau2.data_model.tasks import Task, UserScenario
from tau2.domains.retail.environment import get_environment
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry
from tau2.runner import build_agent
from tau2.user.user_simulator_base import STOP, HalfDuplexUser, UserState

from retail_agent.agent import (
    AGENT_NAME,
    ExperimentalConfirmationAgent,
    ExperimentalJevConfirmationAgent,
    RetailAgent,
    register_agent,
)
from retail_agent.confirmation_d import (
    AuthorizationEvidence,
    AuthorizationVerification,
    Classification,
    ClassificationExchange,
    ConfidenceRegions,
    ConfirmationClassifier,
    RoutingSignals,
    RoutingThresholds,
)
from retail_agent.confirmation_d import classify as classify_jev
from retail_agent.context import build_context
from retail_agent.jev import (
    ConsentEvaluation,
    JevExchange,
    JevSettings,
    JevVerification,
    NoulEvidence,
    VerificationIssue,
)
from retail_agent.llm import InterpretConfirmation
from retail_agent.model import DEFAULT_MODEL
from retail_agent.orchestrator import apply_confirmation, replace_proposal
from retail_agent.state import (
    CancellationAction,
    CustomerDetails,
    IdentityEvidence,
    InferenceRecord,
    OrderDetails,
    Payment,
    WorkflowState,
)
from retail_agent.validation import check_customer_text

ACTION = CancellationAction(
    name="cancel_pending_order", order_id="#A", reason="ordered by mistake"
)


def model_reply(*, content=None, calls=None):
    return litellm.ModelResponse(
        model=DEFAULT_MODEL,
        usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls" if calls else "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                },
            }
        ],
    )


def decision(decision_type, **fields):
    return read(decision_type, **fields)


def read(name, **args):
    return model_reply(
        calls=[
            {
                "id": "untrusted-provider-id",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ]
    )


def update(change, **fields):
    return decision(change, **fields)


def propose(action=ACTION):
    return decision("propose_action", action=action.model_dump())


def interpret(value, question=2):
    return decision(
        "interpret_confirmation",
        interpretation=value,
        proposal_index=question,
        reply_index=question + 1,
    )


def classify(value, question=2, reply=None):
    return decision(
        "interpret_proposal_reply",
        interpretation=value,
        proposal_index=question,
        reply_index=question + 1 if reply is None else reply,
    )


@pytest.fixture(scope="module")
def env():
    return get_environment()


@pytest.fixture
def agent(env):
    return RetailAgent(tools=env.get_tools(), domain_policy=env.get_policy())


@pytest.fixture
def classifier_agent(env):
    return ExperimentalConfirmationAgent(
        tools=env.get_tools(), domain_policy=env.get_policy()
    )


@pytest.fixture
def owned():
    return WorkflowState(
        status="active",
        stage="investigate",
        intent="cancel",
        target_order_id="#A",
        identity=IdentityEvidence(customer_id="alex_lee_1", call_id="lookup"),
        customer_details=CustomerDetails(
            customer_id="alex_lee_1", call_id="profile", order_ids=("#A", "#B")
        ),
        order_details=OrderDetails(
            call_id="order",
            order_id="#A",
            user_id="alex_lee_1",
            status="pending",
            item_ids=(),
            payment_history=(
                Payment(
                    transaction_type="payment",
                    payment_method_id="credit_card_1",
                    amount=30.0,
                ),
            ),
        ),
        conversation_history=[AssistantMessage.text("Welcome")],
    )


def turn(agent, state, text, *responses):
    with patch(
        "retail_agent.llm.litellm.completion", side_effect=responses
    ) as provider:
        reply, returned = agent.generate_next_message(UserMessage.text(text), state)
    assert returned is state and provider.call_count == len(responses)
    assert bool(reply.content) != bool(reply.tool_calls)
    return reply


@pytest.mark.parametrize(
    ("email", "method", "timeout", "use_d"),
    [
        (True, "gift_card", False, False),
        (False, "credit_card", False, False),
        (True, "paypal", False, False),
        (True, "gift_card", True, False),
        (True, "gift_card", False, True),
    ],
)
def test_registered_conversation_executes_one_verified_write(
    email, method, timeout, use_d
):
    env = get_environment()
    before = env.get_db_hash()
    order = next(
        o
        for o in env.tools.db.orders.values()
        if o.status == "pending"
        and o.payment_history[0].payment_method_id.startswith(method)
    )
    original = order.model_copy(deep=True)
    payment = original.payment_history[0]
    if method == "gift_card":
        balance = (
            env.tools.db.users[order.user_id]
            .payment_methods[payment.payment_method_id]
            .balance
        )
    user = env.tools.db.users[order.user_id]
    action = ACTION.model_copy(update={"order_id": order.order_id})
    if email:
        credentials = user.email
        lookup = read("find_user_id_by_email", email=credentials)
    else:
        credentials = f"{user.name.first_name} {user.name.last_name} {user.address.zip}"
        lookup = read(
            "find_user_id_by_name_zip", **user.name.model_dump(), zip=user.address.zip
        )
    turns = iter(
        [
            f"Please cancel {order.order_id}.",
            credentials,
            "I ordered by mistake.",
            "Yes.",
            STOP,
        ]
    )

    class Customer(HalfDuplexUser[UserState]):
        def get_init_state(self, message_history=None):
            return UserState(system_messages=[], messages=message_history or [])

        def generate_next_message(self, message, state):
            reply = UserMessage.text(next(turns), cost=0.0)
            state.messages.extend([message, reply])
            return reply, state

    task = Task(
        id="offline-confirm", user_scenario=UserScenario(instructions="PRIVATE_TASK")
    )
    script = [
        lookup,
        update("set_intent", intent="cancel"),
        update("set_order", order_id=order.order_id),
        decision(
            "request_information",
            field="reason",
        ),
        propose(action),
        route_reply(6) if use_d else interpret("approved", 6),
    ]
    real_dispatch = env.get_response

    def simulate_transport(call):
        observation = real_dispatch(call)
        if timeout and call.name == ACTION.name:
            # The business mutation succeeded, but its response was lost.
            assert not observation.error
            return observation.model_copy(
                update={"content": "Error: Timeout", "error": True}
            )
        return observation

    with (
        patch.dict(registry._agent_factories),
        patch("retail_agent.llm.litellm.completion", side_effect=script) as model,
        patch.object(env, "get_response", side_effect=simulate_transport) as dispatch,
    ):
        if use_d:
            verifier = Mock(return_value=classification(q1=0.99))
            regions = ConfidenceRegions(low=0.2, high=0.8)
            agent = ExperimentalJevConfirmationAgent(
                tools=env.get_tools(),
                domain_policy=env.get_policy(),
                classifier=ConfirmationClassifier(
                    verifier, RoutingThresholds(q7=regions, q8=regions, q9=regions)
                ),
            )
        else:
            register_agent()
            agent = build_agent(AGENT_NAME, env, task=task)
        runner = Orchestrator(
            domain="retail",
            agent=agent,
            user=Customer(),
            environment=env,
            task=task,
            max_steps=25,
            validate_communication=True,
        )
        simulation = runner.run()
    if use_d:
        verifier.assert_called_once()
    state = runner.agent_state
    assert simulation.termination_reason == TerminationReason.USER_STOP
    assert [call.args[0].name for call in dispatch.call_args_list] == [
        "find_user_id_by_email" if email else "find_user_id_by_name_zip",
        "get_user_details",
        "get_order_details",
        "cancel_pending_order",
        *(["get_order_details"] if timeout else []),
    ]
    assert dispatch.call_args_list[3].args[0].arguments == {
        "order_id": original.order_id,
        "reason": action.reason,
    }
    assert model.call_count == len(state.inferences) == len(script)
    assert "PRIVATE_TASK" not in repr(model.call_args_list)
    assert state.termination_reason == "completed" and state.order_verified
    assert (
        state.confirmed_action.action == action
        and state.confirmed_action.reply_index == 7
    )
    assert state.validation_result is state.pending_tool_call is None
    assert state.validation_history[state.execution_result.emitted.call_id].valid
    assert (
        state.execution_result.cancellation
        == state.execution_result.refund
        == "verified"
    )
    assert state.execution_result.outcome == "verified"
    assert state.completed_actions == [state.execution_result]
    assert state.execution_result.emitted.call_id == state.tool_call_history[7].id
    assert state.execution_result.order.call_id == state.tool_call_history[-1].id
    assert len(state.conversation_history) == 9
    assert len(state.tool_call_history) == (10 if timeout else 8)
    assert state.conversation_history[6].content == state.presentation.question
    assert "has been cancelled" in state.conversation_history[-1].content
    assert "refund" in state.resolution
    changed = env.tools.db.orders[original.order_id]
    assert changed.status == "cancelled" and changed.cancel_reason == action.reason
    assert changed.payment_history == [
        payment,
        payment.model_copy(update={"transaction_type": "refund"}),
    ]
    if method == "gift_card":
        assert env.tools.db.users[original.user_id].payment_methods[
            payment.payment_method_id
        ].balance == round(balance + payment.amount, 2)
    assert state.tool_call_history[2].usage == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
    }
    assert state.tool_call_history[2].tool_calls[0].id != "untrusted-provider-id"
    assert env.get_db_hash() != before


def test_ambiguous_then_approved_requires_new_pair(agent, owned):
    first = turn(agent, owned, "I ordered by mistake", propose())
    again = turn(agent, owned, "Maybe", interpret("ambiguous"))
    assert first.content == again.content and owned.presentation.proposal_index == 4
    assert owned.confirmed_action is None and owned.stage == "investigate"
    turn(agent, owned, "Yes", interpret("approved", 4))
    assert (
        owned.stage == "execute_and_verify" and owned.confirmed_action.reply_index == 5
    )
    dispatched = owned.pending_tool_call
    reply = turn(agent, owned, "Actually stop")
    assert reply.tool_calls is None and owned.pending_tool_call == dispatched
    assert "unable to confirm" in reply.content


def test_jev_veto_requires_a_fresh_bound_reply(agent, owned):
    question = turn(agent, owned, "I ordered by mistake", propose())
    verifier = Mock(
        side_effect=[
            ConsentEvaluation(
                passed=False,
                blockers=("outstanding_prerequisite",),
                technical_failure=False,
            ),
            ConsentEvaluation(passed=True, blockers=(), technical_failure=False),
        ]
    )
    agent.consent_verifier = verifier
    reply_text = "Yes, but first tell me when the refund will arrive."
    fresh = turn(agent, owned, reply_text, interpret("approved"))
    verifier.assert_called_once()
    payload = verifier.call_args.args[0]
    assert payload.customer_reply == reply_text
    assert payload.confirmation_question == question.content == fresh.content
    assert payload.proposed_transaction.order_id == ACTION.order_id
    assert owned.presentation.proposal_index == 4
    assert (
        owned.confirmed_action
        is owned.validation_result
        is owned.pending_tool_call
        is None
    )
    assert not owned.validation_history

    approved = turn(agent, owned, "Yes, please proceed.", interpret("approved", 4))
    assert len(approved.tool_calls) == 1 and verifier.call_count == 2
    assert approved.tool_calls[0].name == ACTION.name
    pending = owned.pending_tool_call
    turn(agent, owned, "Yes, please proceed again.")
    assert owned.pending_tool_call == pending and verifier.call_count == 2


@pytest.mark.parametrize("outcome", ["technical", "exception", "invalid_pass"])
def test_jev_unavailable_or_invalid_verdict_fails_closed(agent, owned, outcome):
    turn(agent, owned, "Ordered by mistake.", propose())
    verdict = ConsentEvaluation(
        passed=outcome == "invalid_pass",
        blockers=(),
        technical_failure=True,
    )
    verifier = Mock(return_value=verdict)
    if outcome == "exception":
        verifier.side_effect = RuntimeError("PRIVATE")
    agent.consent_verifier = verifier
    reply = turn(agent, owned, "Yes.", interpret("approved"))
    verifier.assert_called_once()
    assert reply.content == owned.presentation.question
    assert owned.presentation.proposal_index == 4
    assert owned.confirmed_action is owned.pending_tool_call is None
    assert not owned.validation_history


@pytest.mark.parametrize(
    "meaning", ["rejected", "withdrawn", "ambiguous", "stale", "budget"]
)
def test_jev_only_checks_bound_approval(agent, owned, meaning):
    verifier = Mock(side_effect=AssertionError("Must not call Jev"))
    agent.consent_verifier = verifier
    turn(agent, owned, "Ordered by mistake.", propose())
    if meaning == "stale":
        stale = interpret("approved", 0)
        turn(agent, owned, "Yes.", stale, stale)
    elif meaning == "budget":
        owned.step_count = owned.step_limit - 2
        turn(agent, owned, "Yes.", interpret("approved"))
        assert owned.termination_reason == "step_limit_reached"
    else:
        turn(agent, owned, "Please hold off.", interpret(meaning))
    verifier.assert_not_called()
    assert not owned.validation_history


def test_jev_pass_does_not_bypass_python_write_validation(agent, owned):
    turn(agent, owned, "Ordered by mistake.", propose())
    owned.order_details = owned.order_details.model_copy(update={"payment_history": ()})
    verifier = Mock(
        return_value=ConsentEvaluation(
            passed=True, blockers=(), technical_failure=False
        )
    )
    agent.consent_verifier = verifier
    reply = turn(agent, owned, "Yes.", interpret("approved"))
    verifier.assert_called_once()
    assert not reply.tool_calls and "safely" in reply.content
    assert owned.pending_tool_call is None and not owned.validation_history


@pytest.mark.parametrize("answer", ["withdrawn", "rejected"])
def test_no_confirmation(agent, owned, answer):
    turn(agent, owned, "I ordered by mistake", propose())
    turn(agent, owned, "No", interpret(answer))
    assert owned.presentation is owned.confirmed_action is None
    assert owned.stage == "investigate" and owned.pending_tool_call is None


def test_changed_order_requires_fresh_evidence(agent, owned):
    turn(agent, owned, "I ordered by mistake", propose())
    owned.conversation_history.append(UserMessage.text("Yes."))
    apply_confirmation(
        owned,
        InterpretConfirmation(
            decision_type="interpret_confirmation",
            interpretation="approved",
            proposal_index=2,
            reply_index=3,
        ),
    )
    assert owned.confirmed_action is not None
    reply = turn(
        agent,
        owned,
        "I meant #B",
        update("set_order", order_id="#B"),
    )
    assert reply.tool_calls[0].arguments == {"order_id": "#B"}
    assert (
        owned.target_order_id == "#B"
        and owned.pending_tool_call.read_caller == "python"
    )
    assert (
        owned.proposed_action
        is owned.presentation
        is owned.confirmed_action
        is owned.order_details
        is None
    )


def test_initial_selection_reuses_valid_previously_retrieved_details(agent, owned):
    previous = owned.order_details
    owned.target_order_id = None
    reply = turn(
        agent,
        owned,
        "Cancel #A. I ordered it by mistake.",
        update("set_order", order_id="#A"),
        propose(),
    )
    assert owned.order_details is previous and owned.order_verified
    assert owned.presentation.action == ACTION and "#A" in reply.content
    assert owned.pending_tool_call is None and not owned.tool_call_history


@pytest.mark.parametrize("error", ["Error: Timeout", "PRIVATE_FAILURE"])
def test_automatic_order_read_failure_is_bounded_and_customer_can_withdraw(
    agent, owned, error
):
    request = turn(
        agent, owned, "Cancel #B instead.", update("set_order", order_id="#B")
    )
    (initial,) = request.tool_calls
    with patch("retail_agent.llm.litellm.completion", side_effect=AssertionError):
        reply, _ = agent.generate_next_message(
            ToolMessage(role="tool", id=initial.id, content=error, error=True), owned
        )
        if error == "Error: Timeout":
            (retry,) = reply.tool_calls
            assert retry.id != initial.id and retry.arguments == initial.arguments
            assert (
                owned.retry_count == 1
                and owned.pending_tool_call.read_caller == "python"
            )
            reply, _ = agent.generate_next_message(
                ToolMessage(role="tool", id=retry.id, content=error, error=True), owned
            )
    assert not reply.tool_calls and error not in reply.content
    assert owned.target_order_id == "#B" and owned.last_error.code == "read_failed"
    assert owned.pending_tool_call is owned.order_details is None
    assert not owned.order_verified and not owned.validation_history
    reply = turn(agent, owned, "Never mind.", update("withdraw_request"))
    assert not reply.tool_calls and owned.termination_reason == "cancelled"


def test_target_selection_at_step_limit_cannot_prepare_an_order_lookup(agent, owned):
    owned.step_limit = 2
    reply = turn(agent, owned, "Cancel #B instead.", update("set_order", order_id="#B"))
    assert (
        owned.target_order_id == "#B"
        and owned.termination_reason == "step_limit_reached"
    )
    assert not reply.tool_calls and not owned.tool_call_history


@pytest.mark.parametrize(
    "problem", ["wrong_target", "unowned", "status", "no_profile", "wrong_owner"]
)
def test_invalid_proposal_blocked(agent, owned, problem):
    if problem == "wrong_target":
        owned.target_order_id = "#B"
    elif problem == "unowned":
        owned.customer_details = owned.customer_details.model_copy(
            update={"order_ids": ("#B",)}
        )
    elif problem == "status":
        owned.order_details = owned.order_details.model_copy(
            update={"status": "delivered"}
        )
    elif problem == "no_profile":
        owned.customer_details = None
    else:
        owned.order_details = owned.order_details.model_copy(
            update={"user_id": "other"}
        )
    turn(agent, owned, "Cancel it", propose(), propose())
    assert (
        owned.termination_reason == "failed"
        and owned.last_error.code == "invalid_output"
    )
    assert owned.presentation is owned.pending_tool_call is None


def test_stale_confirmation_cannot_progress(agent, owned):
    turn(agent, owned, "Cancel it", propose())
    turn(agent, owned, "Sure", interpret("approved", 0), interpret("approved", 0))
    assert owned.confirmed_action is None and owned.validation_result is None
    assert owned.termination_reason == "failed"


@pytest.mark.parametrize(
    "text",
    [
        "Order #B123 was located.",
        "Hello dana_jones_99",
        "I cancelled it.",
        "Your refund was issued.",
    ],
)
def test_unsafe_text_gets_one_correction(agent, owned, text):
    reply = turn(
        agent,
        owned,
        "Help",
        decision("respond", message=text),
        decision("respond", kind="clarify"),
    )
    assert (
        reply.content == "Could you clarify what you'd like me to do?"
        and owned.last_error is None
    )
    assert reply.usage["prompt_tokens"] == 24 and reply.cost > 0


def test_no_foreign_profile_call(agent, owned):
    bad = read("get_user_details", user_id="foreign")
    turn(agent, owned, "Look up this person", bad, bad)
    assert not owned.tool_call_history and not owned.pending_tool_call


def test_identity_correction_cannot_switch_accounts(agent, owned):
    turn(agent, owned, "Change accounts", update("identity_changed"))
    assert not owned.authenticated and owned.order_details is None
    turn(
        agent,
        owned,
        "new@example.org",
        read("find_user_id_by_email", email="new@example.org"),
    )
    reply, _ = agent.generate_next_message(
        ToolMessage(
            role="tool", id=owned.pending_tool_call.call_id, content="other_user_1"
        ),
        owned,
    )
    assert not owned.authenticated and owned.last_error.code == "different_customer"
    assert "other_user" not in reply.content


def test_step_limit_never_dispatches(agent, owned):
    owned.step_limit = 2
    turn(
        agent,
        owned,
        "Show my profile",
        read("get_user_details", user_id=owned.customer_id),
    )
    assert (
        owned.termination_reason == "step_limit_reached" and not owned.pending_tool_call
    )


def test_changed_reason_is_presented_again(agent, owned):
    turn(agent, owned, "Ordered by mistake", propose())
    revised = ACTION.model_copy(update={"reason": "no longer needed"})
    question = turn(agent, owned, "Actually, I no longer need it.", propose(revised))
    assert revised.reason in question.content and ACTION.reason not in question.content
    assert owned.confirmed_action is None and owned.presentation.proposal_index == 4
    turn(agent, owned, "Yes", interpret("approved", 4))
    assert owned.confirmed_action.action == revised


def test_failed_authentication_requests_correction_without_exposing_error(agent):
    state = agent.get_init_state()
    turn(
        agent,
        state,
        "bad@example.org",
        read("find_user_id_by_email", email="bad@example.org"),
    )
    reply, _ = agent.generate_next_message(
        ToolMessage(
            role="tool",
            id=state.pending_tool_call.call_id,
            content="PRIVATE_FAILURE",
            error=True,
        ),
        state,
    )
    assert "PRIVATE_FAILURE" not in reply.content and not state.authenticated
    assert "email" in reply.content and state.stage == "identify"
    correction = turn(
        agent,
        state,
        "Try good@example.org",
        read("find_user_id_by_email", email="good@example.org"),
    )
    assert correction.tool_calls[0].arguments == {"email": "good@example.org"}


def test_no_transfer_from_advisory_decision(agent, owned):
    reply = turn(
        agent,
        owned,
        "Can I talk to someone?",
        decision("suggest_escalation", reason="Other", summary="PRIVATE"),
    )
    assert reply.tool_calls is None and "PRIVATE" not in reply.content
    assert owned.status == "active" and not owned.pending_tool_call


def test_withdraw_before_approval(agent, owned):
    turn(agent, owned, "Cancel it", propose())
    reply = turn(agent, owned, "Never mind", update("withdraw_request"))
    assert owned.termination_reason == "cancelled" and owned.proposed_action is None
    assert reply.tool_calls is None and not owned.pending_tool_call


def test_model_format_failure_stops_safely(agent, owned):
    invalid = model_reply(content="PRIVATE")
    reply = turn(agent, owned, "Hello", invalid, invalid)
    assert owned.termination_reason == "failed" and "PRIVATE" not in reply.content
    assert not owned.tool_call_history and owned.resolution == reply.content


def test_repeated_order_invalidation_is_rejected(agent, owned):
    turn(
        agent,
        owned,
        "The order details still look wrong.",
        *[update("dispute_order_details") for _ in range(3)],
    )
    assert owned.order_details is None and owned.target_order_id == "#A"
    assert owned.inferences[-1].rejection == "unadvertised_tool"
    assert owned.termination_reason == "failed" and not owned.pending_tool_call


def test_delivered_order_read_explained_without_inference(env, agent, owned):
    order = next(o for o in env.tools.db.orders.values() if o.status == "delivered")
    owned.order_details = None
    request = turn(agent, owned, "Cancel #A", read("get_order_details", order_id="#A"))
    (call,) = request.tool_calls
    record = order.model_copy(
        update={"user_id": owned.customer_id, "order_id": call.arguments["order_id"]}
    )
    observation = ToolMessage(role="tool", id=call.id, content=record.model_dump_json())
    with patch("retail_agent.llm.litellm.completion", side_effect=AssertionError):
        reply, _ = agent.generate_next_message(observation, owned)
    assert (
        reply.content == "Order #A has already been delivered and cannot be cancelled."
    )
    assert (
        reply.tool_calls is None
        and owned.status == "active"
        and owned.last_error is None
    )
    assert len(owned.inferences) == 1 and owned.conversation_history[-1] == reply


@pytest.mark.parametrize(
    "status", ["delivered", "processed", "pending (item modified)"]
)
def test_restriction_uses_verified_order_only(agent, owned, status):
    owned.order_details = owned.order_details.model_copy(update={"status": status})
    reply = turn(
        agent, owned, "Can I cancel?", decision("respond", kind="order_not_pending")
    )
    assert "Order #A" in reply.content and "cannot be cancelled" in reply.content
    assert ("delivered" in reply.content) == (status == "delivered")
    assert owned.last_error is None and owned.status == "active"


@pytest.mark.parametrize(
    "problem",
    [
        "pending",
        "missing",
        "unknown",
        "wrong_owner",
        "wrong_target",
        "stale_profile",
        "wrong_session",
    ],
)
def test_unsupported_restriction_requires_correction(agent, owned, problem):
    if problem != "pending":
        owned.order_details = owned.order_details.model_copy(
            update={"status": "delivered"}
        )
    if problem == "missing":
        owned.order_details = None
    elif problem == "unknown":
        owned.order_details = owned.order_details.model_copy(
            update={"status": "unknown"}
        )
    elif problem == "wrong_owner":
        owned.order_details = owned.order_details.model_copy(
            update={"user_id": "someone_else_1"}
        )
    elif problem == "wrong_target":
        owned.target_order_id = "#B"
    elif problem == "stale_profile":
        owned.customer_details = owned.customer_details.model_copy(
            update={"order_ids": ("#B",)}
        )
    elif problem == "wrong_session":
        owned.session_customer_id = "other_user_1"
    reply = turn(
        agent,
        owned,
        "Can I cancel?",
        decision("respond", kind="order_not_pending"),
        decision("respond", kind="clarify"),
    )
    assert reply.content == "Could you clarify what you'd like me to do?"
    assert owned.status == "active" and not owned.pending_tool_call


def test_missing_order_can_be_read_after_rejected_claim(agent, owned):
    owned.order_details = None
    reply = turn(
        agent,
        owned,
        "Can I cancel?",
        decision("respond", kind="order_not_pending"),
        read("get_order_details", order_id="#A"),
    )
    assert reply.content is None and reply.tool_calls[0].name == "get_order_details"


@pytest.mark.parametrize(
    "invalid",
    [
        {"decision_type": "respond", "message": "I've issued your refund."},
        {
            "decision_type": "respond",
            "kind": "clarify",
            "message": "I've issued your refund.",
        },
        {
            "decision_type": "request_information",
            "field": "reason",
            "question": "I've issued your refund.",
        },
        {"decision_type": "request_information", "field": "I've issued your refund."},
        {"decision_type": "respond", "kind": "refund_issued"},
        {
            "decision_type": "respond",
            "kind": "acknowledge",
            "template": "I've issued your refund.",
        },
    ],
)
def test_untrusted_prose_never_reaches_fallback_or_history(agent, owned, invalid):
    bad = decision(**invalid)
    reply = turn(agent, owned, "Help", bad, bad)
    assert (
        owned.last_error.code == "invalid_output"
        and owned.termination_reason == "failed"
    )
    assert (
        reply.content == owned.resolution
        and "refund" not in owned.model_dump_json().lower()
    )
    assert owned.tool_call_history == []


@pytest.mark.parametrize("field", ["order_id", "intent", "reason"])
def test_already_known_information_is_not_requested(agent, owned, field):
    owned.proposed_action = ACTION
    reply = turn(
        agent,
        owned,
        "Help",
        decision("request_information", field=field),
        decision("respond", kind="clarify"),
    )
    assert reply.content == "Could you clarify what you'd like me to do?"


@pytest.mark.parametrize("reason", ["ordered by mistake", "no longer needed"])
def test_question_and_approval_use_exact_presented_action(agent, owned, reason):
    action = ACTION.model_copy(update={"reason": reason})
    question = turn(agent, owned, reason, propose(action))
    assert (
        question.content
        == f"Would you like me to cancel order #A? The cancellation reason is “{reason}”. Please confirm yes or no."
    )
    assert owned.presentation.question == question.content
    assert owned.presentation.action == owned.proposed_action == action
    assert owned.confirmed_action is owned.validation_result is None
    turn(agent, owned, "Yes", interpret("approved"))
    assert (
        owned.confirmed_action.action == action and owned.stage == "execute_and_verify"
    )


@pytest.mark.parametrize(
    "bad_text", [" ", "Order #B", "Order #X", "Customer alex_lee_1"]
)
def test_rendered_text_retains_structural_checks(owned, bad_text):
    with pytest.raises(ValueError):
        check_customer_text(owned, bad_text)


@pytest.mark.parametrize(
    ("invalid", "use_jev", "use_d"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
)
def test_checkpoint7_runner(tmp_path, invalid, use_jev, use_d):
    from pathlib import Path
    from runpy import run_path

    from tau2.user.user_simulator import UserSimulator

    runner = run_path(str(Path(__file__).parents[1] / "scripts/run_cancellation.py"))
    task = runner["cancellation_case"]()
    action = CancellationAction(
        name=ACTION.name, **task.evaluation_criteria.actions[0].arguments
    )
    db = get_environment().tools.db
    customer = db.users[db.orders[action.order_id].user_id]
    turns = iter(
        [
            f"Cancel {action.order_id}.",
            customer.email,
            "I ordered by mistake.",
            "Yes.",
            STOP,
        ]
    )

    def customer_turn(self, message, state):
        return UserMessage.text(next(turns), cost=0.0), state

    lookup = read("find_user_id_by_email", email=customer.email)
    script = [
        lookup,
        update("set_intent", intent="cancel"),
        update("set_order", order_id=action.order_id),
        decision("request_information", field="reason"),
        propose(action),
        route_reply(6) if use_d else interpret("approved", 6),
    ]
    if invalid:
        lookup.choices[0].message.content = "PRIVATE"
        script = [lookup] * 2
        turns = iter(["Cancel my order", customer.email, STOP])
    settings = (
        JevSettings(api_key=SecretStr("PRIVATE-KEY"), model="jev-1.16.0")
        if use_jev or use_d
        else None
    )
    verification = JevExchange(
        JevVerification(
            evidence=NoulEvidence(q1=0.97, q2=0.4, q3=0.4, q4=0.4),
            latency_seconds=0.1,
            model="jev-1.16.0",
        )
    )
    with (
        patch.dict(registry._agent_factories),
        patch.object(UserSimulator, "generate_next_message", customer_turn),
        patch("retail_agent.llm.litellm.completion", side_effect=script) as model,
        patch("retail_agent.jev.verify", return_value=verification) as verifier,
        patch(
            "retail_agent.confirmation_d.classify",
            return_value=ClassificationExchange(classification(q1=0.90)),
        ) as routed_verifier,
    ):
        summary = runner["run"](
            tmp_path,
            jev_settings=settings if use_jev else None,
            configuration_d_settings=settings if use_d else None,
            intent_handling="intent-split" if use_d else "intent-legacy",
        )
    assert routed_verifier.call_count == int(use_d)
    if use_d:
        assert summary["intent_handling"] == "intent-split"
        outcome = summary["configuration_d"]
        assert outcome["jev_calls"] == outcome["semantically_authorized"] == 1
        assert len(outcome["write_call_ids"]) == 1
        assert outcome["routing_thresholds"]["q7"] == {"low": 0.95, "high": 0.99}
    assert verifier.call_count == int(use_jev)
    if use_jev:
        assert summary["consent_experiment"]["completed_checks"] == 1
        assert summary["consent_experiment"]["passed"] == 1
        trace = (tmp_path / "consent.jsonl").read_text()
        assert all(
            text not in trace
            for text in ("PRIVATE-KEY", customer.email, action.order_id)
        )
    else:
        assert not (tmp_path / "consent.jsonl").exists()
    assert model.call_count == len(script)
    trace = (tmp_path / "workflow.jsonl").read_text()
    assert "PRIVATE" not in trace and customer.email not in trace
    assert action.order_id not in trace and task.id not in repr(model.call_args_list)
    assert summary["single_call_per_turn"]
    assert summary["reward"] == int(not invalid)
    assert summary["one_authorized_cancellation"] is not invalid
    assert summary["rejections"] == (["mixed_content"] * 2 if invalid else [])
    assert summary["workflow_stop"] == ("failed" if invalid else "completed")
    if invalid:
        events = [json.loads(line) for line in trace.splitlines()]
        rejected = [
            r for event in events for r in event["inferences"] if r["rejection"]
        ]
        assert [r["format_retry"] for r in rejected] == [0, 1]
        assert all(r["function_name"] == "find_user_id_by_email" for r in rejected)
        assert all(r["redacted_arguments"] == {"email": "<redacted>"} for r in rejected)
        assert rejected[-1]["feedback"]["code"] == "invalid_output"
        assert rejected[-1]["rejection_state"]["termination"] == "failed"


@pytest.mark.parametrize("customer_prefix", ["", "#"])
@pytest.mark.parametrize("model_prefix", ["", "#"])
def test_order_target_accepts_equivalent_whole_references(
    agent, owned, customer_prefix, model_prefix
):
    owned.target_order_id = owned.order_details = None
    owned.customer_details = owned.customer_details.model_copy(
        update={"order_ids": ("#00123",)}
    )
    reply = turn(
        agent,
        owned,
        f"Cancel order {customer_prefix}00123.",
        update("set_order", order_id=model_prefix + "00123"),
    )
    assert owned.target_order_id == "#00123"
    assert reply.tool_calls[0].arguments == {"order_id": "#00123"}
    assert owned.pending_tool_call.read_caller == "python"
    assert not owned.order_verified and not owned.validation_history


@pytest.mark.parametrize(
    ("customer_text", "proposed", "code"),
    [
        ("Cancel order 00123.", "123", "unsupported_order_reference"),
        ("Cancel order 100123.", "#00123", "unsupported_order_reference"),
        ("Cancel order #00123-X.", "#00123", "unsupported_order_reference"),
        ("Cancel order ##00123.", "#00123", "unsupported_order_reference"),
        ("Cancel order 00123.9.", "#00123", "unsupported_order_reference"),
        ("Cancel order 00123.", "##00123", "invalid_order_reference_format"),
        ("Cancel order 00123.", "#00123/9", "invalid_order_reference_format"),
        ("Cancel order 00123.", "example", "invalid_order_reference_format"),
        ("Cancel order 00123.", "１２３", "invalid_order_reference_format"),
        ("Cancel order 88888.", "#88888", "unauthorized_order_reference"),
        ("Cancel order 00124.", "#00123", "unsupported_order_reference"),
        (
            "Cancel order 00124. My ZIP is 00123.",
            "#00123",
            "unsupported_order_reference",
        ),
    ],
)
def test_order_target_rejects_malformed_partial_unsupported_and_foreign_references(
    agent, owned, customer_text, proposed, code
):
    owned.target_order_id = owned.order_details = None
    owned.customer_details = owned.customer_details.model_copy(
        update={"order_ids": ("#00123", "#00124", "#123")}
    )
    bad = update("set_order", order_id=proposed)
    reply = turn(agent, owned, customer_text, bad, bad)
    assert owned.termination_reason == "failed"
    from retail_agent.validation import DecisionRejected, check_target

    with pytest.raises(DecisionRejected) as exc:
        check_target(owned, proposed)
    assert exc.value.code == code
    assert (
        owned.last_error.detail_code == code
        or owned.inferences[0].rejection == "unadvertised_tool"
    )
    assert owned.target_order_id is None and not reply.tool_calls


def test_newer_order_reference_supersedes_old_customer_evidence(agent, owned):
    owned.target_order_id = owned.order_details = None
    owned.conversation_history.append(UserMessage.text("Please cancel #A."))
    reply = turn(
        agent,
        owned,
        "Actually, cancel #B.",
        update("set_order", order_id="#A"),
        update("set_order", order_id="#B"),
    )
    assert owned.inferences[0].rejection == "unsupported_order_reference"
    assert reply.tool_calls[0].arguments == {"order_id": "#B"}


def test_canonical_proposal_is_bound_to_customer_confirmation(agent, owned):
    order_id = "#W0001234"
    owned.target_order_id = order_id
    owned.customer_details = owned.customer_details.model_copy(
        update={"order_ids": (order_id,)}
    )
    owned.order_details = owned.order_details.model_copy(update={"order_id": order_id})
    reply = turn(
        agent,
        owned,
        "Ordered by mistake.",
        propose(ACTION.model_copy(update={"order_id": "W0001234"})),
    )
    assert owned.presentation.action.order_id == order_id
    assert (
        order_id in reply.content
        and not reply.tool_calls
        and not owned.validation_history
    )


@pytest.mark.parametrize("intent_handling", ["intent-legacy", "intent-split"])
def test_authentication_then_intent_replays_failed_simulation_transition(
    agent, env, intent_handling
):
    agent.intent_handling = intent_handling
    order = next(
        o
        for o in sorted(env.tools.db.orders.values(), key=lambda o: o.order_id)
        if o.status == "pending"
        and len(o.payment_history) == 1
        and o.payment_history[0].transaction_type == "payment"
        and o.payment_history[0].amount > 0
    )
    customer = env.tools.db.users[order.user_id]
    state = agent.get_init_state(
        [AssistantMessage.text("Hi! How can I help you today?")]
    )
    db_hash = env.get_db_hash()
    turn(agent, state, "Hello! I would like to cancel my entire order, please.")
    turn(
        agent,
        state,
        f"Sure, my email address is {customer.email}.",
        read("find_user_id_by_email", email=customer.email),
    )
    identity = ToolMessage(
        role="tool", id=state.pending_tool_call.call_id, content=customer.user_id
    )
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[update("set_intent", intent="cancel")],
    ) as provider:
        lookup, _ = agent.generate_next_message(identity, state)
    assert provider.call_count == 1 and len(lookup.tool_calls) == 1
    assert "set_intent" in {
        t["function"]["name"] for t in provider.call_args.kwargs["tools"]
    }
    assert lookup.tool_calls[0].name == "get_user_details"
    assert state.pending_tool_call.read_caller == "python"
    profile = ToolMessage(
        role="tool",
        id=state.pending_tool_call.call_id,
        content=customer.model_dump_json(),
    )
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[decision("request_information", field="order_id")],
    ) as provider:
        question, _ = agent.generate_next_message(profile, state)
    assert (
        provider.call_count == 1
        and question.content == "Which order would you like to cancel?"
    )
    assert "set_intent" not in {
        t["function"]["name"] for t in provider.call_args.kwargs["tools"]
    }
    bare = order.order_id.removeprefix("#")
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[update("set_order", order_id=order.order_id)],
    ) as provider:
        lookup, _ = agent.generate_next_message(
            UserMessage.text(
                f"I want to cancel my entire order with the order number {bare}. I ordered it by mistake."
            ),
            state,
        )
    assert provider.call_count == 1
    schemas = {
        t["function"]["name"]: t["function"]["parameters"]
        for t in provider.call_args_list[0].kwargs["tools"]
    }
    assert order.order_id in schemas["set_order"]["properties"]["order_id"]["enum"]
    assert schemas[
        "set_intent" if intent_handling == "intent-legacy" else "change_intent"
    ]["properties"]["intent"]["enum"] == ["unsupported"]
    assert "get_user_details" not in schemas
    assert lookup.tool_calls[0].name == "get_order_details" and not lookup.content
    assert lookup.tool_calls[0].arguments == {"order_id": order.order_id}
    assert state.pending_tool_call.read_caller == "python"
    assert not any(record.rejection for record in state.inferences)
    assert not state.order_verified and not state.validation_history
    observation = ToolMessage(
        role="tool", id=lookup.tool_calls[0].id, content=order.model_dump_json()
    )
    with patch(
        "retail_agent.llm.litellm.completion",
        return_value=propose(ACTION.model_copy(update={"order_id": order.order_id})),
    ) as provider:
        proposal, _ = agent.generate_next_message(observation, state)
    assert "set_intent" not in {
        t["function"]["name"] for t in provider.call_args.kwargs["tools"]
    }
    assert (
        state.order_verified
        and state.presentation
        and order.order_id in proposal.content
    )
    assert env.get_db_hash() == db_hash


def test_intent_then_authentication_collects_profile_without_inference(agent):
    state = agent.get_init_state()
    email = "alex@example.org"
    turn(
        agent,
        state,
        f"Cancel my order. My email is {email}.",
        update("set_intent", intent="cancel"),
        read("find_user_id_by_email", email=email),
    )
    observation = ToolMessage(
        role="tool", id=state.pending_tool_call.call_id, content="alex_lee_1"
    )
    with patch("retail_agent.llm.litellm.completion", side_effect=AssertionError):
        request, _ = agent.generate_next_message(observation, state)
    assert request.tool_calls[0].name == "get_user_details"
    assert request.tool_calls[0].arguments == {"user_id": "alex_lee_1"}
    assert state.pending_tool_call.read_caller == "python"


@pytest.mark.parametrize("error", ["Error: Timeout", "PRIVATE_FAILURE"])
def test_failed_automatic_profile_read_is_bounded_and_preserves_withdrawal(
    agent, owned, error
):
    owned.customer_details = owned.order_details = owned.target_order_id = None
    first = turn(
        agent,
        owned,
        "Please cancel my order.",
        decision("request_information", field="order_id"),
    )
    first_request = first.tool_calls[0]
    with patch("retail_agent.llm.litellm.completion", side_effect=AssertionError):
        failure, _ = agent.generate_next_message(
            ToolMessage(role="tool", id=first_request.id, content=error, error=True),
            owned,
        )
        if error == "Error: Timeout":
            (retry,) = failure.tool_calls
            assert (
                retry.id != first_request.id
                and retry.arguments == first_request.arguments
            )
            assert owned.retry_count == 1
            failure, _ = agent.generate_next_message(
                ToolMessage(role="tool", id=retry.id, content=error, error=True), owned
            )
    assert not failure.tool_calls and error not in failure.content
    assert owned.pending_tool_call is None and owned.customer_details is None
    assert owned.last_error.code == "read_failed"
    stopped = turn(agent, owned, "Never mind.", update("withdraw_request"))
    assert owned.termination_reason == "cancelled" and not stopped.tool_calls


def test_valid_profile_is_reused_and_identity_change_invalidates_it(agent, owned):
    reply = turn(
        agent, owned, "Please cancel #A.", decision("respond", kind="acknowledge")
    )
    assert owned.customer_details and not reply.tool_calls
    reply = turn(
        agent, owned, "I need to change the identification.", update("identity_changed")
    )
    assert (
        not reply.tool_calls
        and not owned.authenticated
        and owned.customer_details is None
    )
    email = "alex@example.org"
    turn(agent, owned, email, read("find_user_id_by_email", email=email))
    with patch("retail_agent.llm.litellm.completion", side_effect=AssertionError):
        request, _ = agent.generate_next_message(
            ToolMessage(
                role="tool", id=owned.pending_tool_call.call_id, content="alex_lee_1"
            ),
            owned,
        )
    assert request.tool_calls[0].name == "get_user_details"
    assert owned.customer_details is None and not owned.order_verified


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        (
            "set_order",
            {"order_id": "PRIVATE@example.org"},
            "invalid_order_reference_format",
        ),
        ("set_order", {"order_id": "#PRIVATE"}, "unauthorized_order_reference"),
        ("set_order", {"order_id": "#B"}, "unsupported_order_reference"),
    ],
)
def test_specific_recovery_and_private_trace(agent, owned, name, arguments, code):
    owned.target_order_id = owned.order_details = None
    with patch(
        "retail_agent.llm.litellm.completion", return_value=read(name, **arguments)
    ) as provider:
        reply, _ = agent.generate_next_message(
            UserMessage.text("Please cancel #A."), owned
        )
    assert provider.call_count == 2
    first, second = owned.inferences
    assert first.function_name == second.function_name == name
    assert first.normalized_decision["decision_type"] == "update_objective"
    assert first.normalized_decision["change"] == name
    assert first.rejection == second.rejection == code
    assert first.rejection_detail == second.rejection_detail == owned.last_error.message
    assert first.evidence_retry == 0 and second.evidence_retry == 1
    assert first.format_retry == second.format_retry == 0
    assert first.feedback is None
    supplied = json.loads(provider.call_args.kwargs["messages"][1]["content"])[
        "feedback"
    ]
    assert (
        second.feedback == supplied
        and supplied["code"] == code
        and supplied["instruction"]
    )
    assert first.rejection_state["status"] == "active"
    assert second.rejection_state["status"] == "terminated"
    assert second.rejection_state["termination"] == "failed"
    if name == "set_order":
        assert second.redacted_arguments == {"order_id": "<redacted>"}
        assert second.normalized_decision["order_id"] == "<redacted>"
    assert "PRIVATE" not in second.model_dump_json() + reply.content
    assert (
        "#A" not in first.model_dump_json()
        and "alex_lee_1" not in first.model_dump_json()
    )
    assert not reply.tool_calls


def test_format_trace_redacts_free_text_and_unknown_fields(agent, owned):
    bad = read("respond", kind="clarify", PRIVATE_KEY="PRIVATE_VALUE")
    turn(agent, owned, "Can you help?", bad, bad)
    first, second = owned.inferences
    assert first.function_name == "respond"
    assert first.redacted_arguments == {
        "kind": "<redacted>",
        "<unknown field>": "<redacted>",
    }
    assert first.normalized_decision is None and first.rejection == "tool_arguments"
    assert first.format_retry == 0 and second.format_retry == 1
    assert second.feedback["code"] == "invalid_output"
    assert "PRIVATE" not in first.model_dump_json() + second.model_dump_json()


def test_experimental_classifier_preserves_baseline_and_only_replaces_bound_menu(
    classifier_agent, owned
):
    policy, tools = classifier_agent.domain_policy, classifier_agent.tools
    assert build_context(
        owned, policy, tools, proposal_reply_classifier=True
    ) == build_context(owned, policy, tools)
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    assert build_context(
        owned, policy, tools, proposal_reply_classifier=True
    ) == build_context(owned, policy, tools)
    owned.conversation_history.append(UserMessage.text("Yes."))
    baseline = build_context(owned, policy, tools)
    current = build_context(owned, policy, tools, proposal_reply_classifier=True)
    assert baseline.messages == current.messages
    assert "interpret_confirmation" in [t["function"]["name"] for t in baseline.tools]
    (tool,) = current.tools
    function = tool["function"]
    params = function["parameters"]
    assert function["name"] == "interpret_proposal_reply" and function["strict"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["interpretation", "proposal_index", "reply_index"]
    assert params["properties"]["interpretation"]["enum"] == [
        "approved",
        "rejected",
        "ambiguous",
        "interrupted",
        "rejected_and_interrupted",
    ]
    for index in ("proposal_index", "reply_index"):
        assert params["properties"][index]["type"] == "integer"
        assert params["properties"][index]["minimum"] == 0


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Yes, go ahead.", "approved"),
        ("No, please keep my order.", "rejected"),
        ("Maybe.", "ambiguous"),
        ("Only if the refund is immediate.", "ambiguous"),
    ],
)
def test_experimental_ordinary_confirmation_routes_once(
    classifier_agent, owned, text, label
):
    question = turn(classifier_agent, owned, "I ordered by mistake.", propose())
    reply = turn(classifier_agent, owned, text, classify(label))
    assert [r.function_name for r in owned.inferences[-1:]] == [
        "interpret_proposal_reply"
    ]
    if label == "approved":
        assert reply.tool_calls[0].name == "cancel_pending_order"
        assert reply.tool_calls[0].arguments == {
            "order_id": "#A",
            "reason": ACTION.reason,
        }
        assert owned.confirmed_action.action == ACTION
        assert owned.validation_history[owned.pending_tool_call.call_id].valid
    elif label == "rejected":
        assert (
            not reply.tool_calls
            and owned.status == "active"
            and owned.presentation is None
        )
        assert owned.proposed_action == ACTION and owned.confirmed_action is None
    else:
        assert (
            reply.content == question.content and owned.presentation.proposal_index == 4
        )
        assert not reply.tool_calls and owned.confirmed_action is None


def test_experimental_binding_does_not_prove_a_synthetic_approval_is_semantic_consent(
    classifier_agent, owned
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    reply = turn(
        classifier_agent,
        owned,
        "Only if the refund is immediate.",
        classify("approved"),
    )
    assert reply.tool_calls[0].name == "cancel_pending_order"
    assert owned.validation_history[owned.pending_tool_call.call_id].valid


@pytest.mark.parametrize(
    (
        "text",
        "label",
        "function",
        "arguments",
        "target",
        "intent",
        "termination",
        "read_name",
    ),
    [
        (
            "Cancel #B instead.",
            "interrupted",
            "set_order",
            {"order_id": "#B"},
            "#A",
            "cancel",
            None,
            None,
        ),
        (
            "I gave you the wrong account information.",
            "interrupted",
            "identity_changed",
            {},
            None,
            "cancel",
            None,
            None,
        ),
        (
            "Stop the entire request.",
            "interrupted",
            "withdraw_request",
            {},
            "#A",
            "cancel",
            "cancelled",
            None,
        ),
        (
            "Actually, return it.",
            "interrupted",
            "set_intent",
            {"intent": "unsupported"},
            "#A",
            "cancel",
            None,
            None,
        ),
        (
            "No, return it instead.",
            "rejected_and_interrupted",
            "set_intent",
            {"intent": "unsupported"},
            "#A",
            "cancel",
            None,
            None,
        ),
        (
            "No, cancel #B instead.",
            "rejected_and_interrupted",
            "set_order",
            {"order_id": "#B"},
            "#A",
            "cancel",
            None,
            None,
        ),
    ],
)
def test_experimental_interruption_delegates_once(
    classifier_agent,
    owned,
    text,
    label,
    function,
    arguments,
    target,
    intent,
    termination,
    read_name,
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[classify(label), decision(function, **arguments)],
    ) as provider:
        reply, _ = classifier_agent.generate_next_message(UserMessage.text(text), owned)
    first, second = [call.kwargs for call in provider.call_args_list]
    initial, delegated = [
        json.loads(request["messages"][1]["content"]) for request in (first, second)
    ]
    assert initial["conversation"] == delegated["conversation"]
    assert sum(m.content == text for m in owned.conversation_history) == 1
    assert (
        initial["proposal"] == delegated["proposal"]
        and initial["verified"] == delegated["verified"]
    )
    assert "proposal_index" in initial and "proposal_index" not in delegated
    names = {tool["function"]["name"] for tool in second["tools"]}
    assert names.isdisjoint(
        {
            "set_intent",
            "set_order",
            "interpret_confirmation",
            "interpret_proposal_reply",
        }
    )
    assert (function in names) == (function not in {"set_intent", "set_order"})
    if function in {"set_intent", "set_order"}:
        assert owned.inferences[-1].rejection == "unadvertised_tool"
    assert owned.target_order_id == target and owned.intent == intent
    assert owned.termination_reason == termination and owned.confirmed_action is None
    assert not owned.validation_history
    if read_name:
        assert not reply.content and reply.tool_calls[0].name == read_name
        assert reply.tool_calls[0].arguments == {"order_id": target}
        assert owned.pending_tool_call.read_caller == "python"
    else:
        assert reply.content and not reply.tool_calls


@pytest.mark.parametrize("text", ["Has it shipped?", "Yes, but has it shipped?"])
def test_experimental_followup_requires_a_fresh_confirmation(
    classifier_agent, owned, text
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    evidence = owned.order_details
    reply = turn(
        classifier_agent,
        owned,
        text,
        classify("interrupted"),
        read("get_order_details", order_id="#A"),
    )
    assert (
        not reply.tool_calls and owned.inferences[-1].rejection == "unadvertised_tool"
    )
    assert owned.proposed_action == ACTION and owned.presentation is None
    assert owned.order_details == evidence and not owned.validation_history
    reply = turn(
        classifier_agent, owned, "Show me the cancellation proposal again.", propose()
    )
    assert not reply.tool_calls and owned.presentation.proposal_index == 6
    write = turn(classifier_agent, owned, "Yes.", classify("approved", question=6))
    assert write.tool_calls[0].name == "cancel_pending_order"


def test_experimental_reason_correction_rebinds_to_the_new_proposal(
    classifier_agent, owned
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    updated = ACTION.model_copy(update={"reason": "no longer needed"})
    reply = turn(
        classifier_agent,
        owned,
        "Actually, I no longer need it.",
        classify("interrupted"),
        propose(updated),
    )
    assert updated.reason in reply.content and owned.proposed_action == updated
    assert not reply.tool_calls and owned.confirmed_action is None
    stale = owned.model_copy(deep=True)
    bad = classify("approved", question=2, reply=3)
    reply = turn(classifier_agent, stale, "Yes.", bad, bad)
    assert not reply.tool_calls and stale.termination_reason == "failed"
    reply = turn(classifier_agent, owned, "Yes.", classify("approved", question=4))
    assert reply.tool_calls[0].arguments == {"order_id": "#A", "reason": updated.reason}


@pytest.mark.parametrize(
    "bad",
    [
        classify("approved", question=1, reply=3),
        classify("approved", question=2, reply=4),
        classify("withdrawn"),
        decision(
            "interpret_proposal_reply", interpretation="approved", proposal_index=2
        ),
        decision(
            "interpret_proposal_reply",
            interpretation="approved",
            proposal_index=-1,
            reply_index=3,
        ),
        interpret("approved"),
    ],
)
def test_experimental_invalid_classifier_respects_bounded_recovery(
    classifier_agent, owned, bad
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    reply = turn(classifier_agent, owned, "Yes.", bad, bad)
    assert not reply.tool_calls and owned.termination_reason == "failed"
    assert owned.confirmed_action is None and not owned.validation_history


@pytest.mark.parametrize("situation", ["consumed", "invalidated", "superseded"])
def test_experimental_classifier_hidden_for_ineligible_reply(
    classifier_agent, owned, situation
):
    from retail_agent.state import Confirmation

    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    owned.conversation_history.append(UserMessage.text("Yes."))
    if situation == "consumed":
        owned.confirmed_action = Confirmation(
            action=ACTION, proposal_index=2, reply_index=3
        )
    elif situation == "invalidated":
        owned.presentation = None
    else:
        owned.conversation_history.append(AssistantMessage.text("Could you clarify?"))
        owned.conversation_history.append(UserMessage.text("Yes."))
    policy, tools = classifier_agent.domain_policy, classifier_agent.tools
    assert build_context(
        owned, policy, tools, proposal_reply_classifier=True
    ) == build_context(owned, policy, tools)


def test_experimental_interruption_has_no_format_retry_or_approval_reuse(
    classifier_agent, owned
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    reply = turn(
        classifier_agent,
        owned,
        "Yes, but has it shipped?",
        classify("interrupted"),
        interpret("approved"),
    )
    assert reply.content == "Could you clarify what you'd like me to do?"
    assert (
        owned.status == "active"
        and owned.presentation is owned.confirmed_action is None
    )
    assert owned.inferences[-1].rejection == "unadvertised_tool"
    assert not owned.validation_history and not reply.tool_calls


def test_experimental_interruption_cannot_delegate_past_step_budget(
    classifier_agent, owned
):
    turn(classifier_agent, owned, "I ordered by mistake.", propose())
    owned.step_limit = owned.step_count + 2
    reply = turn(classifier_agent, owned, "Has it shipped?", classify("interrupted"))
    assert not reply.tool_calls and owned.termination_reason == "step_limit_reached"
    assert owned.presentation is owned.confirmed_action is None


@pytest.fixture
def independent_agent(env):
    mock = Mock()
    regions = ConfidenceRegions(low=0.2, high=0.8)
    agent = ExperimentalJevConfirmationAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        classifier=ConfirmationClassifier(
            mock, RoutingThresholds(q7=regions, q8=regions, q9=regions)
        ),
    )
    return agent, mock


def route_reply(question=2):
    return decision(
        "interpret_confirmation", proposal_index=question, reply_index=question + 1
    )


def classification(*, q1=0.4, q2=0, q3=0, q4=0, q5=0.97, q7=0.1, q8=0.1, q9=0.1):
    return Classification(
        authorization=AuthorizationVerification(
            evidence=AuthorizationEvidence(q1=q1, q2=q2, q3=q3, q4=q4, q5=q5),
            model="jev-1.16.0",
            latency_seconds=0.1,
        ),
        routing_signals=RoutingSignals(q7=q7, q8=q8, q9=q9),
    )


def test_d_exact_projection_and_bound_only_wire_change(independent_agent, owned):
    agent, verifier = independent_agent
    assert build_context(owned, agent.domain_policy, agent.tools) == build_context(
        owned, agent.domain_policy, agent.tools, independent_confirmation=True
    )
    question = turn(agent, owned, "I ordered by mistake.", propose())
    verifier.assert_not_called()
    reply_text = " Yes, cancel it! "
    bound = owned.model_copy(deep=True)
    bound.conversation_history.append(UserMessage.text(reply_text))
    original = build_context(bound, agent.domain_policy, agent.tools)
    experimental = build_context(
        bound, agent.domain_policy, agent.tools, independent_confirmation=True
    )
    assert original.messages[-1] == experimental.messages[-1]
    assert [s["function"]["name"] for s in original.tools] == [
        s["function"]["name"] for s in experimental.tools
    ]
    changes = {
        a["function"]["name"]
        for a, b in zip(original.tools, experimental.tools, strict=True)
        if a != b
    }
    assert changes == {"interpret_confirmation", "respond"}
    function = next(
        t["function"]
        for t in experimental.tools
        if t["function"]["name"] == "interpret_confirmation"
    )
    assert (
        function["strict"] and function["parameters"]["additionalProperties"] is False
    )
    assert function["parameters"]["required"] == ["proposal_index", "reply_index"]
    assert (
        "Classify unclear or conditional replies as ambiguous"
        not in experimental.messages[0]["content"]
    )
    verifier.return_value = classification(
        q1=0.97, q2=0.4, q3=0.4, q4=0.4, q7=1, q8=1, q9=1
    )
    response = turn(agent, owned, reply_text, route_reply())
    verifier.assert_called_once()
    state = verifier.call_args.args[0]
    assert state.model_dump(mode="json") == {
        "proposed_transaction": {
            "action": ACTION.name,
            "order_id": "#A",
            "reason": ACTION.reason,
        },
        "confirmation_question": question.content,
        "customer_reply": reply_text,
    }
    assert response.tool_calls[0].name == ACTION.name and not response.content
    assert owned.validation_history[owned.pending_tool_call.call_id].valid
    turn(agent, owned, "Yes, cancel it again.")
    verifier.assert_called_once()


def test_d_q5_veto_can_only_reconfirm_even_when_other_signals_pass(
    independent_agent, owned
):
    agent, verifier = independent_agent
    question = turn(agent, owned, "I ordered by mistake.", propose())
    verifier.return_value = classification(q1=1, q5=0.96)
    reply = turn(agent, owned, "Yes, go ahead.", route_reply())
    assert reply.content == question.content
    assert not reply.tool_calls
    assert owned.confirmed_action is None and not owned.validation_history
    check = owned.inferences[-1].confirmation_check
    assert check["authorization"]["blockers"] == ["insufficient_object_of_consent"]
    assert check["authorization"]["thresholds"]["min_object_of_consent"] == 0.97


def test_d_rejects_old_luna_schema_and_stale_binding(independent_agent, owned):
    agent, verifier = independent_agent
    turn(agent, owned, "I ordered by mistake.", propose())
    old = owned.model_copy(deep=True)
    turn(agent, old, "Yes.", interpret("approved"), interpret("approved"))
    assert old.status == "terminated" and not old.validation_history
    reply = turn(agent, owned, "Yes.", route_reply(0))
    verifier.assert_not_called()
    assert not reply.tool_calls and owned.presentation is None
    assert not owned.validation_history


@pytest.mark.parametrize(
    "failure", ("invalid_B", "technical_A", "provider_exception", "conflict")
)
def test_d_failure_or_conflict_only_clarifies(independent_agent, owned, failure):
    agent, verifier = independent_agent
    turn(agent, owned, "I ordered by mistake.", propose())
    verifier.return_value = classification(q8=1, q9=1)
    if failure == "invalid_B":
        verifier.return_value = classification(q8=1).model_copy(
            update={
                "routing_issues": (
                    VerificationIssue(code="invalid_answer", question="q7"),
                ),
            }
        )
    elif failure == "technical_A":
        verifier.return_value = Classification(
            authorization=AuthorizationVerification(
                latency_seconds=0, issues=(VerificationIssue(code="timeout"),)
            ),
            routing_signals=RoutingSignals(q7=1, q8=1, q9=0),
        )
    elif failure == "provider_exception":
        verifier.side_effect = RuntimeError("private")
    reply = turn(agent, owned, "My answer is complicated.", route_reply())
    verifier.assert_called_once()
    assert reply.content == "Could you clarify what you'd like me to do?"
    assert (
        owned.status == "active"
        and owned.presentation is owned.confirmed_action is None
    )
    assert not owned.validation_history


@pytest.mark.parametrize("destination", ("decline", "terminate", "reconfirm"))
def test_d_nonapproval_transitions(independent_agent, owned, destination):
    agent, verifier = independent_agent
    prompt = turn(agent, owned, "I ordered by mistake.", propose())
    verifier.return_value = classification(
        q7=1 if destination == "decline" else 0,
        q8=1 if destination == "terminate" else 0,
    )
    reply = turn(agent, owned, "I don't know.", route_reply())
    assert not reply.tool_calls and not owned.validation_history
    if destination == "reconfirm":
        assert (
            reply.content == prompt.content and owned.presentation.proposal_index == 4
        )
        verifier.return_value = classification(q1=0.99)
        reply = turn(agent, owned, "Yes.", route_reply(4))
        assert reply.tool_calls[0].name == ACTION.name
    elif destination == "decline":
        assert reply.content.startswith("I won't proceed")
        assert (
            owned.presentation is None
            and owned.status == "active"
            and owned.order_verified
        )
        assert owned.proposed_action is None
    else:
        assert owned.status == "terminated" and owned.termination_reason == "cancelled"
        assert owned.presentation is owned.proposed_action is None


@pytest.mark.parametrize(
    "kind", ("order", "reason", "followup", "objective", "declined_reproposal")
)
def test_d_delegates_original_reply_once(independent_agent, owned, kind):
    agent, verifier = independent_agent
    turn(agent, owned, "I ordered by mistake.", propose())
    verifier.return_value = classification(
        q7=int(kind in ("objective", "declined_reproposal")), q9=1
    )
    revised = ACTION.model_copy(update={"reason": "no longer needed"})
    text, response = {
        "order": ("Keep #A. Cancel #B instead.", update("set_order", order_id="#B")),
        "reason": ("Actually, I no longer need it.", propose(revised)),
        "followup": (
            "Before you cancel, check whether it has shipped.",
            read("get_order_details", order_id="#A"),
        ),
        "objective": (
            "No, keep it and return the order instead.",
            update("set_intent", intent="unsupported"),
        ),
        "declined_reproposal": (
            "Don't cancel this one. What are my options?",
            propose(),
        ),
    }[kind]
    reply = turn(agent, owned, text, route_reply(), response)
    verifier.assert_called_once()
    assert sum(message.content == text for message in owned.conversation_history) == 1
    assert owned.confirmed_action is None and not owned.validation_history
    if kind == "reason":
        assert owned.presentation.action == revised and revised.reason in reply.content
    else:
        assert owned.presentation is None and not reply.tool_calls
        assert reply.content == "Could you clarify what you'd like me to do?"
        if kind in ("order", "objective", "followup"):
            assert owned.intent == "cancel" and owned.status == "active"
            assert owned.target_order_id == "#A"
            assert owned.inferences[-1].rejection == "unadvertised_tool"


def test_d_delegation_disables_classification_and_additional_inferences(
    independent_agent, owned
):
    agent, verifier = independent_agent
    turn(agent, owned, "I ordered by mistake.", propose())
    verifier.return_value = classification(q9=1)
    reply = turn(
        agent, owned, "Please check the status first.", route_reply(), route_reply()
    )
    verifier.assert_called_once()
    assert not reply.tool_calls and not owned.validation_history
    assert owned.presentation is None


def test_d_alternative_function_does_not_invoke_jev(independent_agent, owned):
    agent, verifier = independent_agent
    turn(agent, owned, "I ordered by mistake.", propose())
    turn(agent, owned, "End the entire request.", update("withdraw_request"))
    verifier.assert_not_called()
    assert owned.termination_reason == "cancelled"


@pytest.mark.parametrize(
    ("reply", "scores"),
    [
        ("Only if you guarantee a refund.", {"q2": 0.8, "q1": 1, "q9": 1}),
        ("Check tracking before you cancel.", {"q3": 0.8, "q1": 1, "q9": 1}),
        ("Use gift credit instead.", {"q4": 0.8, "q1": 1, "q9": 1}),
        ("No, please keep it.", {"q7": 1}),
        ("Please end the whole request.", {"q8": 1}),
        ("Never mind.", {"q7": 0.5, "q8": 0.5}),
        ("Cancel it and leave it active.", {"q4": 0.8, "q1": 1, "q8": 1, "q9": 1}),
    ],
)
def test_d_nonapprovals_never_emit_cancellation(
    independent_agent, owned, reply, scores
):
    agent, verifier = independent_agent
    turn(agent, owned, "Ordered by mistake.", propose())
    verifier.return_value = classification(**scores)
    responses = [route_reply()]
    if scores.get("q9") == 1 and scores.get("q8") != 1:
        responses.append(read("get_order_details", order_id="#A"))
    response = turn(agent, owned, reply, *responses)
    verifier.assert_called_once()
    assert all(call.name != ACTION.name for call in response.tool_calls or [])
    assert owned.confirmed_action is None and not owned.validation_history
    check = next(r.confirmation_check for r in owned.inferences if r.confirmation_check)
    assert not check["authorization"]["passed"]
    assert "write_call_id" not in check


@pytest.mark.parametrize("after_veto", ["approve", "correct", "withdraw"])
def test_d_fresh_input_after_incorrect_veto(independent_agent, owned, after_veto):
    agent, verifier = independent_agent
    turn(agent, owned, "Ordered by mistake.", propose())
    verifier.return_value = classification(q1=1, q5=0.96)
    turn(agent, owned, "I authorize this cancellation.", route_reply())
    assert owned.status == "active" and owned.presentation.proposal_index == 4
    assert not owned.validation_history
    if after_veto == "withdraw":
        turn(agent, owned, "End the entire request.", update("withdraw_request"))
        assert verifier.call_count == 1 and owned.status == "terminated"
        assert not owned.validation_history
        return
    expected = ACTION
    if after_veto == "correct":
        expected = ACTION.model_copy(update={"reason": "no longer needed"})
        patched = classification(q1=1, q4=1, q9=1)
        verifier.return_value = patched
        turn(
            agent,
            owned,
            "The reason is now that I no longer need it.",
            route_reply(4),
            propose(expected),
        )
        assert owned.presentation.action == expected and not owned.validation_history
    verifier.return_value = classification(q1=1)
    response = turn(
        agent,
        owned,
        "Yes, cancel it now.",
        route_reply(owned.presentation.proposal_index),
    )
    (call,) = response.tool_calls
    assert call.arguments == expected.model_dump(exclude={"name"})
    assert len(owned.validation_history) == 1
    check = owned.inferences[-1].confirmation_check
    assert check["write_call_id"] == call.id
    assert check["reply_index"] == owned.confirmed_action.reply_index


def test_d_reply_without_proposal_and_alternative_write_requests_do_not_reach_jev(
    independent_agent, owned
):
    agent, verifier = independent_agent
    turn(agent, owned, "Go ahead.", route_reply(0), route_reply(0))
    verifier.assert_not_called()
    assert not owned.validation_history
    assert owned.pending_tool_call is None


def test_d_replaces_binding_during_provider_call_without_consuming_stale_pass(
    independent_agent, owned
):
    agent, verifier = independent_agent
    turn(agent, owned, "Ordered by mistake.", propose())
    revised = ACTION.model_copy(update={"reason": "no longer needed"})

    def replace(_payload):
        replace_proposal(owned, revised)
        return classification(q1=1)

    verifier.side_effect = replace
    reply = turn(agent, owned, "Yes, proceed.", route_reply())
    assert not reply.tool_calls and not owned.validation_history
    check = owned.inferences[-1].confirmation_check
    assert check["status"] == "binding_changed"
    assert "authorization" not in check and "write_call_id" not in check


@pytest.mark.parametrize("wire_failure", ["timeout", "unavailable", "malformed"])
def test_d_provider_wire_failures_cannot_reach_set_b_or_emit(env, owned, wire_failure):
    regions = ConfidenceRegions(low=0.2, high=0.8)
    settings = JevSettings(api_key=SecretStr("PRIVATE-KEY"), model="jev-1.16.0")
    agent = ExperimentalJevConfirmationAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        classifier=ConfirmationClassifier(
            lambda state: classify_jev(state, settings).result,
            RoutingThresholds(q7=regions, q8=regions, q9=regions),
        ),
    )

    def send(client, request, **kwargs):
        if wire_failure == "timeout":
            raise httpx.ReadTimeout("PRIVATE-FAILURE", request=request)
        return httpx.Response(
            503 if wire_failure == "unavailable" else 200,
            request=request,
            content=b"{",
        )

    turn(agent, owned, "Ordered by mistake.", propose())
    with patch.object(
        httpx.Client, "send", autospec=True, side_effect=send
    ) as provider:
        reply = turn(agent, owned, "Yes, proceed.", route_reply())
    provider.assert_called_once()
    check = owned.inferences[-1].confirmation_check
    assert check["authorization"]["technical_failure"] and check["routing"] is None
    assert not reply.tool_calls and not owned.validation_history
    assert "PRIVATE" not in json.dumps(check)


def test_d_write_boundary_rejects_missing_grant_after_valid_classification(
    independent_agent, owned
):
    from retail_agent import orchestrator

    agent, verifier = independent_agent
    turn(agent, owned, "Ordered by mistake.", propose())
    verifier.return_value = classification(q1=1)
    original = orchestrator._start_cancellation

    def lose_grant(*args, **kwargs):
        assert kwargs["independent_confirmation"] and kwargs["grant"] is not None
        return original(*args, **(kwargs | {"grant": None}))

    with patch.object(orchestrator, "_start_cancellation", side_effect=lose_grant):
        reply = turn(agent, owned, "Yes, please cancel.", route_reply())
    assert not reply.tool_calls and not owned.validation_history
    assert owned.confirmed_action is None
    check = owned.inferences[-1].confirmation_check
    assert check["authorization"]["passed"]
    assert check["write_status"] == "missing_or_stale_authorization"
    assert "write_call_id" not in check


def test_d_raw_write_tool_selection_has_no_authorization_path(independent_agent, owned):
    agent, verifier = independent_agent
    turn(agent, owned, "Ordered by mistake.", propose())
    raw_write = decision(
        "cancel_pending_order", order_id=ACTION.order_id, reason=ACTION.reason
    )
    reply = turn(agent, owned, "Yes, please cancel.", raw_write, raw_write)
    verifier.assert_not_called()
    assert not reply.tool_calls and not owned.validation_history
    assert owned.inferences[-1].function_name == "<unrecognized>"
    assert owned.inferences[-1].rejection is not None


@pytest.mark.parametrize(
    ("initial", "replacement"), [(None, "cancel"), ("cancel", "unsupported")]
)
def test_intent_available_on_first_decision_only(agent, owned, initial, replacement):
    owned.intent = initial
    text = (
        "Please cancel my order."
        if initial is None
        else "Actually, I want to return it."
    )
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[
            update("set_intent", intent=replacement),
            decision("respond", kind="clarify"),
        ],
    ) as provider:
        reply, _ = agent.generate_next_message(UserMessage.text(text), owned)
    first, second = [
        {t["function"]["name"]: t["function"]["parameters"] for t in c.kwargs["tools"]}
        for c in provider.call_args_list
    ]
    assert first["set_intent"]["properties"]["intent"]["enum"] == (
        ["cancel", "unsupported"] if initial is None else ["unsupported"]
    )
    assert "set_intent" not in second
    assert owned.intent == replacement and not reply.tool_calls
    if replacement == "unsupported":
        assert owned.target_order_id is None and owned.order_details is None


def test_ineligible_intent_change_is_rejected_after_parsing(agent, owned):
    from retail_agent import orchestrator
    from retail_agent.llm import UpdateObjective

    evidence = (
        owned.target_order_id,
        owned.identity,
        owned.customer_details,
        owned.order_details,
    )
    original = orchestrator.request_decision

    def request(state, policy, tools, **kwargs):
        if state.last_error is not None:
            return original(state, policy, tools, **kwargs)
        decision = UpdateObjective(
            decision_type="update_objective", change="set_intent", intent="unsupported"
        )
        state.inferences.append(
            InferenceRecord(stage=state.stage, model="synthetic", latency_seconds=0)
        )
        return decision

    stored = UserMessage.text("Please cancel #A.")
    owned.conversation_history.append(stored)
    unsolicited = ToolMessage(role="tool", id="synthetic-result", content="unused")
    with (
        patch.object(orchestrator, "request_decision", side_effect=request),
        patch.object(orchestrator, "_observe"),
        patch(
            "retail_agent.llm.litellm.completion",
            return_value=decision("respond", kind="clarify"),
        ),
    ):
        reply, _ = agent.generate_next_message(unsolicited, owned)
    first = owned.inferences[0]
    assert first.rejection == "intent_change_unavailable"
    assert owned.intent == "cancel" and not reply.tool_calls
    assert (
        owned.target_order_id,
        owned.identity,
        owned.customer_details,
        owned.order_details,
    ) == evidence


def test_format_correction_retries_first_customer_decision(agent, owned):
    turn(
        agent,
        owned,
        "Actually, can I return it?",
        model_reply(content="invalid"),
        update("set_intent", intent="unsupported"),
        decision("respond", kind="clarify"),
    )
    assert owned.intent == "unsupported"
    assert [r.format_retry for r in owned.inferences] == [0, 1, 0]


@pytest.mark.parametrize(
    ("old", "new", "text"),
    [
        ("cancel", "unsupported", "Actually I want to return it."),
        ("unsupported", "cancel", "Actually, please cancel the order."),
    ],
)
def test_split_intent_customer_change_uses_existing_transition(
    agent, owned, old, new, text
):
    agent.intent_handling = "intent-split"
    owned.intent = old
    allowed, correction = (
        update("change_intent", intent=new),
        decision("respond", kind="clarify"),
    )
    with patch(
        "retail_agent.llm.litellm.completion", side_effect=[allowed, correction]
    ) as provider:
        reply, _ = agent.generate_next_message(UserMessage.text(text), owned)
    first, second = [
        {t["function"]["name"] for t in c.kwargs["tools"]}
        for c in provider.call_args_list
    ]
    assert "change_intent" in first and "set_intent" not in first
    assert {"change_intent", "set_intent"}.isdisjoint(second)
    assert owned.intent == new and not reply.tool_calls
    assert owned.inferences[0].function_name == "change_intent"
    assert owned.inferences[0].normalized_decision["change"] == "set_intent"


@pytest.mark.parametrize(
    ("payload", "source", "error"),
    [
        (
            {"change": "set_intent", "intent": "unsupported"},
            "change_intent",
            "intent_change_unavailable",
        ),
        (
            {"change": "correct_order"},
            "dispute_order_details",
            "order_correction_unavailable",
        ),
        (
            {"change": "set_order", "order_id": "#B"},
            "set_order",
            "order_change_unavailable",
        ),
    ],
)
def test_split_tool_result_rejects_injected_objective_change(
    agent, owned, payload, source, error
):
    from retail_agent import orchestrator
    from retail_agent.llm import UpdateObjective

    agent.intent_handling = "intent-split"
    owned.conversation_history.append(
        UserMessage.text("Actually, I want to cancel #B.")
    )
    before = (owned.intent, owned.target_order_id, owned.order_details)
    normalized = UpdateObjective(decision_type="update_objective", **payload)

    def inject(_context):
        return normalized, InferenceRecord(
            stage="investigate",
            model="synthetic",
            latency_seconds=0,
            function_name=source,
        )

    unsolicited = ToolMessage(role="tool", id="synthetic-result", content="unused")
    with (
        patch.object(orchestrator, "_observe"),
        patch.object(orchestrator, "infer", side_effect=inject),
    ):
        reply, _ = agent.generate_next_message(unsolicited, owned)
    assert not reply.tool_calls
    assert (owned.intent, owned.target_order_id, owned.order_details) == before
    assert {r.rejection for r in owned.inferences} == {error}


def test_split_new_customer_order_correction_still_emits_read(agent, owned):
    agent.intent_handling = "intent-split"
    reply = turn(agent, owned, "Cancel #B instead.", update("set_order", order_id="#B"))
    assert reply.tool_calls[0].name == "get_order_details"
    assert reply.tool_calls[0].arguments == {"order_id": "#B"}
    assert owned.target_order_id == "#B" and owned.order_details is None


def test_initial_order_selection_after_profile_result(agent, env):
    agent.intent_handling = "intent-split"
    state = agent.get_init_state([AssistantMessage.text("Welcome")])
    order = next(o for o in env.tools.db.orders.values() if o.status == "pending")
    customer = env.tools.db.users[order.user_id]
    turn(
        agent,
        state,
        f"Cancel {order.order_id}. My email is {customer.email}.",
        update("set_intent", intent="cancel"),
        read("find_user_id_by_email", email=customer.email),
    )
    profile, _ = agent.generate_next_message(
        ToolMessage(
            role="tool", id=state.pending_tool_call.call_id, content=customer.user_id
        ),
        state,
    )
    assert profile.tool_calls[0].name == "get_user_details"
    with patch(
        "retail_agent.llm.litellm.completion",
        return_value=update("set_order", order_id=order.order_id),
    ) as provider:
        reply, _ = agent.generate_next_message(
            ToolMessage(
                role="tool",
                id=profile.tool_calls[0].id,
                content=customer.model_dump_json(),
            ),
            state,
        )
    names = {t["function"]["name"] for t in provider.call_args.kwargs["tools"]}
    assert "set_order" in names and {"set_intent", "change_intent"}.isdisjoint(names)
    assert state.target_order_id == order.order_id
    assert reply.tool_calls[0].name == "get_order_details"
