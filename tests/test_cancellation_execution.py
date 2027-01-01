"""Exercise the write boundary and reconciliation with synthetic private observations."""

import json
from unittest.mock import patch

import pytest
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment

from retail_agent.agent import RetailAgent
from retail_agent.llm import InterpretConfirmation, UpdateObjective
from retail_agent.orchestrator import (
    apply_confirmation,
    apply_objective_change,
    render_confirmation,
)
from retail_agent.state import (
    CancellationAction,
    CustomerDetails,
    ExecutionResult,
    IdentityEvidence,
    InferenceRecord,
    OrderDetails,
    Payment,
    PendingToolCall,
    Presentation,
    WorkflowState,
)
from retail_agent.tools import prepare_cancellation
from retail_agent.validation import validate_cancellation

ACTION = CancellationAction(
    name="cancel_pending_order", order_id="#A", reason="no longer needed"
)
APPROVAL = InterpretConfirmation(
    decision_type="interpret_confirmation",
    interpretation="approved",
    proposal_index=0,
    reply_index=1,
)
PAYMENT = Payment(
    transaction_type="payment", payment_method_id="gift_card_1", amount=25.0
)
REFUND = PAYMENT.model_copy(update={"transaction_type": "refund"})


@pytest.fixture(scope="module")
def agent():
    env = get_environment()
    return RetailAgent(tools=env.get_tools(), domain_policy=env.get_policy())


@pytest.fixture
def presented():
    question = render_confirmation(ACTION)
    return WorkflowState(
        status="active",
        stage="investigate",
        intent="cancel",
        target_order_id="#A",
        session_customer_id="alex_lee_1",
        identity=IdentityEvidence(call_id="auth", customer_id="alex_lee_1"),
        customer_details=CustomerDetails(
            call_id="profile", customer_id="alex_lee_1", order_ids=("#A", "#B")
        ),
        order_details=OrderDetails(
            call_id="order",
            user_id="alex_lee_1",
            order_id="#A",
            status="pending",
            item_ids=(),
            payment_history=(PAYMENT,),
        ),
        proposed_action=ACTION,
        presentation=Presentation(action=ACTION, proposal_index=0, question=question),
        conversation_history=[AssistantMessage.text(question)],
    )


@pytest.fixture
def approved(presented):
    presented.conversation_history.append(UserMessage.text("Yes"))
    apply_confirmation(presented, APPROVAL)
    presented.stage = "validate"
    return presented


def approve(agent, state):
    record = InferenceRecord(
        stage="investigate",
        model="offline",
        latency_seconds=0.2,
        cost_usd=0.01,
        prompt_tokens=11,
        completion_tokens=4,
    )
    with patch(
        "retail_agent.orchestrator.infer", return_value=(APPROVAL, record)
    ) as model:
        reply, _ = agent.generate_next_message(UserMessage.text("Yes"), state)
    model.assert_called_once()
    return reply


@pytest.fixture
def dispatched(agent, presented):
    before = presented.order_details
    reply = approve(agent, presented)
    (call,) = reply.tool_calls
    assert reply.content is None and call.name == ACTION.name
    assert call.arguments == {"order_id": "#A", "reason": ACTION.reason}
    assert reply.cost == 0.01 and reply.usage["prompt_tokens"] == 11
    write = presented.pending_tool_call
    history = presented.validation_history[call.id]
    assert write.call_id == call.id and history.valid
    assert (
        history.action == write.call == ACTION
        and history.approval == presented.confirmed_action
    )
    assert history.before == write.before == before
    assert write.before is not before and history.before is not write.before
    assert write.before.payment_history[0] is not before.payment_history[0]
    assert presented.validation_result is presented.order_details is None
    assert not presented.order_verified
    assert presented.execution_result is None and not presented.completed_actions
    return presented


def record(**changes):
    data = {
        "order_id": "#A",
        "user_id": "alex_lee_1",
        "status": "cancelled",
        "cancel_reason": ACTION.reason,
        "items": [],
        "fulfillments": [],
        "payment_history": [PAYMENT.model_dump(), REFUND.model_dump()],
        "address": {
            "address1": "",
            "address2": "",
            "city": "",
            "country": "",
            "state": "",
            "zip": "01234",
        },
    }
    return json.dumps(data | changes)


def observe(agent, state, content, *, error=False, source=None):
    message = ToolMessage(
        role="tool",
        id=source or state.pending_tool_call.call_id,
        content=content,
        error=error,
    )
    with patch("retail_agent.orchestrator.infer", side_effect=AssertionError):
        reply, _ = agent.generate_next_message(message, state)
    assert bool(reply.content) != bool(reply.tool_calls)
    return reply


def write_count(state):
    return sum(
        m.tool_calls[0].name == ACTION.name
        for m in state.tool_call_history
        if isinstance(m, AssistantMessage)
    )


@pytest.mark.parametrize(
    "problem",
    [
        "no_identity",
        "wrong_session",
        "foreign_order",
        "foreign_profile",
        "unlisted",
        "other_target",
        "delivered",
        "modified",
        "missing_payments",
        "prior_refund",
        "zero_payment",
        "no_approval",
        "no_presentation",
        "changed_reason",
        "new_turn",
        "changed_prompt",
        "wrong_stage",
        "withdrawn",
        "outstanding",
        "uncertain",
        "completed",
        "budget",
        "invalid_reason",
    ],
)
def test_invalid_cancellation_never_formats_a_write(agent, approved, problem):
    s = approved
    order = s.order_details
    action = ACTION
    match problem:
        case "no_identity":
            s.identity = None
        case "wrong_session":
            s.session_customer_id = "other_user_1"
        case "foreign_order":
            s.order_details = order.model_copy(update={"user_id": "other_user_1"})
        case "foreign_profile":
            s.customer_details = s.customer_details.model_copy(
                update={"customer_id": "other_user_1"}
            )
        case "unlisted":
            s.customer_details = s.customer_details.model_copy(
                update={"order_ids": ("#B",)}
            )
        case "other_target":
            s.target_order_id = "#B"
        case "delivered":
            s.order_details = order.model_copy(update={"status": "delivered"})
        case "modified":
            s.order_details = order.model_copy(
                update={"status": "pending (item modified)"}
            )
        case "missing_payments":
            s.order_details = order.model_copy(update={"payment_history": ()})
        case "prior_refund":
            s.order_details = order.model_copy(
                update={"payment_history": (PAYMENT, REFUND)}
            )
        case "zero_payment":
            s.order_details = order.model_copy(
                update={
                    "payment_history": (PAYMENT.model_copy(update={"amount": 0.0}),)
                }
            )
        case "no_approval":
            s.confirmed_action = None
        case "no_presentation":
            s.presentation = None
        case "changed_reason":
            action = ACTION.model_copy(update={"reason": "ordered by mistake"})
        case "new_turn":
            s.conversation_history.append(UserMessage.text("Actually wait"))
        case "changed_prompt":
            s.conversation_history[0] = AssistantMessage.text("Another order?")
        case "wrong_stage":
            s.stage = "investigate"
        case "withdrawn":
            s.status = "terminated"
        case "outstanding":
            s.pending_tool_call = PendingToolCall(call_id="previous", call=ACTION)
        case "uncertain" | "completed":
            result = ExecutionResult(
                emitted=PendingToolCall(call_id="old", call=ACTION),
                outcome="uncertain" if problem == "uncertain" else "verified",
            )
            if problem == "completed":
                s.completed_actions.append(result)
            else:
                s.execution_result = result
        case "budget":
            s.step_count = s.step_limit
        case "invalid_reason":
            action = ACTION.model_copy(update={"reason": "unsupported"})
    s.validation_result = validate_cancellation(s, action)
    assert not s.validation_result.valid and s.validation_result.errors
    s.stage = "execute_and_verify"
    with pytest.raises(ValueError):
        prepare_cancellation(s, agent.tools)
    assert not s.tool_call_history


@pytest.mark.parametrize(
    "change",
    [
        "identity",
        "customer_details",
        "order_details",
        "confirmed_action",
        "pending",
        "budget",
        "arguments",
        "missing_tool",
    ],
)
def test_validation_is_rechecked_at_dispatch(agent, approved, change):
    state = approved
    state.validation_result = validate_cancellation(state, ACTION)
    assert state.validation_result.valid
    state.stage = "execute_and_verify"
    tools = agent.tools
    if change in {"identity", "customer_details", "order_details"}:
        setattr(
            state,
            change,
            getattr(state, change).model_copy(update={"call_id": "refreshed"}),
        )
    elif change == "pending":
        state.pending_tool_call = PendingToolCall(call_id="old", call=ACTION)
    elif change == "confirmed_action":
        state.confirmed_action = None
    elif change == "budget":
        state.step_count = state.step_limit
    elif change == "arguments":
        state.proposed_action = ACTION.model_copy(
            update={"reason": "ordered by mistake"}
        )
    else:
        tools = []
    with pytest.raises(ValueError):
        prepare_cancellation(state, tools)


@pytest.mark.parametrize(
    "bad",
    [
        "invalid",
        record(user_id="PRIVATE"),
        record(order_id="#B"),
        record(status="pending"),
        record(cancel_reason="ordered by mistake"),
        record(payment_history=[]),
        record(payment_history=[PAYMENT.model_dump()]),
        record(
            payment_history=[
                PAYMENT.model_dump(),
                REFUND.model_dump(),
                REFUND.model_dump(),
            ]
        ),
        record(
            payment_history=[
                PAYMENT.model_dump(),
                REFUND.model_dump() | {"amount": 24.99},
            ]
        ),
        record(
            payment_history=[
                PAYMENT.model_dump(),
                REFUND.model_dump() | {"payment_method_id": "PRIVATE"},
            ]
        ),
    ],
)
def test_uncertain_result_reconciles_by_read_only(agent, dispatched, bad):
    state = dispatched
    original = state.pending_tool_call
    request = observe(agent, state, bad)
    (call,) = request.tool_calls
    assert call.name == "get_order_details" and call.arguments == {"order_id": "#A"}
    assert state.pending_tool_call.verification_for == original.call_id
    assert state.execution_result.outcome == "uncertain" and not state.completed_actions
    if bad in {"invalid", record(user_id="PRIVATE"), record(order_id="#B")}:
        assert state.order_details is state.execution_result.order is None
    else:
        assert state.order_details == state.execution_result.order
        assert state.order_details.call_id == original.call_id
        assert state.order_details.status == json.loads(bad)["status"]
    assert state.execution_result.emitted.before.status == "pending"
    reply = observe(agent, state, record())
    assert (
        "has been cancelled" in reply.content
        and state.termination_reason == "completed"
    )
    assert (
        state.execution_result.emitted == original
        and state.execution_result.order.call_id == call.id
    )
    assert write_count(state) == 1 and state.completed_actions == [
        state.execution_result
    ]


def test_ambiguous_write_followed_by_pending_is_not_retried(agent, dispatched):
    state = dispatched
    observe(agent, state, "Error: Timeout", error=True)
    reply = observe(
        agent,
        state,
        record(
            status="pending", cancel_reason=None, payment_history=[PAYMENT.model_dump()]
        ),
    )
    assert (
        state.termination_reason == "failed"
        and state.execution_result.outcome == "uncertain"
    )
    assert "couldn't verify" in reply.content and write_count(state) == 1
    assert not state.completed_actions


def test_only_verification_timeout_retries_once(agent, dispatched):
    state = dispatched
    observe(agent, state, "Error: Timeout", error=True)
    first = state.pending_tool_call
    retry = observe(agent, state, "Error: Timeout", error=True)
    assert (
        retry.tool_calls[0].name == "get_order_details"
        and retry.tool_calls[0].id != first.call_id
    )
    assert state.retry_count == 1
    final = observe(agent, state, "Error: Timeout", error=True)
    assert final.tool_calls is None and state.termination_reason == "failed"
    assert state.execution_result.outcome == "uncertain" and write_count(state) == 1


def test_precondition_rejection_invalidates_evidence(agent, dispatched):
    state = dispatched
    reply = observe(
        agent, state, "Error: Non-pending order cannot be cancelled", error=True
    )
    assert reply.tool_calls is None and state.stage == "investigate"
    assert (
        state.execution_result.outcome == "failed"
        and state.last_error.code == "order_changed"
    )
    assert (
        state.order_details is state.confirmed_action is state.validation_result is None
    )
    assert state.proposed_action is None and write_count(state) == 1


def test_duplicate_and_unmatched_results_cannot_repeat_execution(agent, dispatched):
    state = dispatched
    pending = state.pending_tool_call
    observe(agent, state, record(), source="wrong")
    assert state.pending_tool_call == pending and state.execution_result is None
    with pytest.raises(ValueError):
        prepare_cancellation(state, agent.tools)
    observe(agent, state, record())
    before = state.model_dump()
    observe(agent, state, record(), source=pending.call_id)
    assert state.model_dump() == before and write_count(state) == 1


@pytest.mark.parametrize("verified", [True, False])
def test_result_at_step_limit_is_still_reconciled(agent, dispatched, verified):
    dispatched.step_count = dispatched.step_limit
    reply = observe(agent, dispatched, record() if verified else "bad")
    assert reply.tool_calls is None and write_count(dispatched) == 1
    assert dispatched.termination_reason == (
        "completed" if verified else "step_limit_reached"
    )


def test_withdrawal_cannot_undo_already_dispatched_write(agent, dispatched):
    state = dispatched
    apply_objective_change(
        state,
        UpdateObjective(decision_type="update_objective", change="withdraw_request"),
    )
    reply = observe(agent, state, record())
    assert "has been cancelled" in reply.content
    assert state.status == "terminated" and state.termination_reason == "cancelled"
    assert state.execution_result.outcome == "verified" and write_count(state) == 1


def test_invalid_payment_evidence_prevents_emission(agent, presented):
    presented.order_details = presented.order_details.model_copy(
        update={"payment_history": ()}
    )
    reply = approve(agent, presented)
    assert not reply.tool_calls and presented.pending_tool_call is None
    assert presented.validation_result.errors[0].code == "payments"
    assert presented.stage == "investigate" and not presented.confirmed_action


def test_transient_read_retry_preserves_caller_and_arguments(agent, presented):
    from retail_agent.orchestrator import emit_read
    from retail_agent.state import OrderLookup

    call = OrderLookup(name="get_order_details", order_id="#A")
    presented.order_details = None
    first, _ = emit_read(presented, call, "llm", agent.tools)
    retry = observe(agent, presented, "Error: Timeout", error=True)
    assert retry.tool_calls[0].arguments == first.tool_calls[0].arguments
    assert retry.tool_calls[0].id != first.tool_calls[0].id
    assert presented.pending_tool_call.read_caller == "llm"
    final = observe(agent, presented, "Error: Timeout", error=True)
    assert presented.retry_count == 1 and not final.tool_calls
    assert not presented.order_verified


def test_cancellation_at_step_limit_cannot_emit(agent, presented):
    presented.step_limit = 3
    reply = approve(agent, presented)
    assert presented.termination_reason == "step_limit_reached"
    assert not reply.tool_calls and write_count(presented) == 0


def test_reconciliation_keeps_original_attempt_across_state_round_trip(
    agent, dispatched
):
    original = dispatched.pending_tool_call
    observe(agent, dispatched, "Error: Timeout", error=True)
    restored = WorkflowState.model_validate_json(dispatched.model_dump_json())
    observe(agent, restored, record(), source=original.call_id)
    assert restored.pending_tool_call.verification_for == original.call_id
    observe(agent, restored, record())
    assert (
        restored.execution_result.emitted == original
        and restored.termination_reason == "completed"
    )


def test_late_result_after_identity_reset_keeps_private_evidence(agent, dispatched):
    apply_objective_change(
        dispatched,
        UpdateObjective(decision_type="update_objective", change="identity_changed"),
    )
    reply = observe(agent, dispatched, record())
    assert "#A" not in reply.content and not dispatched.authenticated
    assert dispatched.order_details is None
    assert dispatched.completed_actions[0].emitted.call == ACTION


def test_missing_cancellation_tool_fails_before_dispatch(agent, presented):
    limited = RetailAgent(
        tools=[t for t in agent.tools if t.name != ACTION.name],
        domain_policy=agent.domain_policy,
    )
    reply = approve(limited, presented)
    assert (
        presented.termination_reason == "failed"
        and presented.last_error.code == "write_blocked"
    )
    assert not reply.tool_calls and not presented.tool_call_history
    assert presented.validation_result is None and not presented.validation_history


def test_only_a_complete_set_of_refunds_can_verify_split_payment(agent, presented):
    second = Payment(
        transaction_type="payment", payment_method_id="paypal_2", amount=12.5
    )
    presented.order_details = presented.order_details.model_copy(
        update={"payment_history": (PAYMENT, second)}
    )
    approve(agent, presented)
    incomplete = [PAYMENT.model_dump(), second.model_dump(), REFUND.model_dump()]
    request = observe(agent, presented, record(payment_history=incomplete))
    assert request.tool_calls[0].name == "get_order_details"
    complete = incomplete + [second.model_dump() | {"transaction_type": "refund"}]
    observe(agent, presented, record(payment_history=complete))
    assert presented.termination_reason == "completed" and write_count(presented) == 1


def test_timeout_then_cancelled_without_refund(agent, dispatched):
    state = dispatched
    write = state.pending_tool_call
    observe(agent, state, "Error: Timeout", error=True)
    read = state.pending_tool_call
    reply = observe(agent, state, record(payment_history=[PAYMENT.model_dump()]))
    result = state.execution_result
    assert result.emitted == write and write.before.status == "pending"
    assert write.before.payment_history == (PAYMENT,) and PAYMENT.amount == 25
    assert state.order_details.status == "cancelled"
    assert state.order_details.call_id == read.call_id != write.call_id
    assert result.order == state.order_details
    assert (result.cancellation, result.refund) == ("verified", "uncertain")
    assert result.outcome == "uncertain" and not state.completed_actions
    assert state.validation_history[write.call_id].approval == state.confirmed_action
    assert state.validation_result is None and state.pending_tool_call is None
    assert (state.status, state.termination_reason) == ("terminated", "failed")
    assert reply.content == (
        "Your order is marked as cancelled. I couldn't verify whether the refund was issued."
    )
    assert write_count(state) == 1


@pytest.mark.parametrize(
    "payload,error",
    [
        ("invalid", False),
        (record(order_id="#B"), False),
        (record(user_id="other_user_1"), False),
        (record(), True),
    ],
)
def test_invalid_recovery_preserves_direct_observation(
    agent, dispatched, payload, error
):
    state = dispatched
    write = state.pending_tool_call
    observe(agent, state, record(payment_history=[PAYMENT.model_dump()]))
    latest = state.order_details
    assert latest.status == "cancelled" and latest.call_id == write.call_id
    read = state.pending_tool_call
    observe(agent, state, record(), source=write.call_id)
    assert state.pending_tool_call == read and state.order_details == latest
    reply = observe(agent, state, payload, error=error)
    assert state.order_details == state.execution_result.order == latest
    assert state.execution_result.outcome == "uncertain"
    assert "marked as cancelled" in reply.content and write_count(state) == 1


@pytest.mark.parametrize(
    "result,error",
    [
        (record(), False),
        ("Error: Non-pending order cannot be cancelled", True),
        ("Error: Timeout", True),
    ],
)
def test_spent_approval_cannot_be_reactivated(agent, dispatched, result, error):
    state = dispatched
    write = state.pending_tool_call
    observe(agent, state, result, error=error)
    assert state.validation_result is None
    if state.execution_result.outcome == "failed":
        assert state.execution_result.cancellation == "failed"
        assert state.execution_result.refund == "not_applicable"
    if state.execution_result.outcome == "uncertain":
        assert state.order_details is None and not state.order_verified
    with pytest.raises(ValueError):
        prepare_cancellation(state, agent.tools)
    # Replay against otherwise eligible evidence, isolating the spent approval gate.
    history = state.validation_history[write.call_id]
    replay = state.model_copy(
        update={
            "status": "active",
            "stage": "execute_and_verify",
            "termination_reason": None,
            "order_details": history.before,
            "proposed_action": history.action,
            "presentation": history.presentation,
            "confirmed_action": history.approval,
            "validation_result": history,
            "pending_tool_call": None,
            "execution_result": None,
            "completed_actions": [],
            "conversation_history": state.conversation_history[:2],
        }
    )
    check = validate_cancellation(replay, ACTION, recheck=True)
    assert [e.code for e in check.errors] == ["confirmation"]
    with pytest.raises(ValueError):
        prepare_cancellation(replay, agent.tools)
    assert write_count(state) == 1


def test_quantity_change_blocks_success_and_preserves_frozen_items(agent, presented):
    item = {
        "name": "shirt",
        "item_id": "1",
        "product_id": "2",
        "price": 12.5,
        "options": {},
    }
    presented.order_details = presented.order_details.model_copy(
        update={"item_ids": ("1", "1"), "product_ids": ("2", "2")}
    )
    approve(agent, presented)
    write = presented.pending_tool_call
    observe(agent, presented, record(items=[item]))
    observe(agent, presented, record(items=[item]))
    result = presented.execution_result
    assert result.order.item_ids == ("1",)
    assert result.emitted.before.item_ids == ("1", "1")
    assert result.outcome == "uncertain" and not presented.completed_actions
    assert result.cancellation == result.refund == "verified"
    with pytest.raises(ValueError):
        write.before.payment_history[0].amount = 1
    assert presented.validation_history[write.call_id].before == write.before


def test_changed_original_payment_blocks_refund_verification(agent, dispatched):
    altered = record(
        payment_history=[
            PAYMENT.model_dump() | {"amount": 20},
            REFUND.model_dump() | {"amount": 20},
        ]
    )
    observe(agent, dispatched, altered)
    observe(agent, dispatched, altered)
    result = dispatched.execution_result
    assert result.order.payment_history[0].amount == 20
    assert result.emitted.before.payment_history == (PAYMENT,)
    assert result.cancellation == "verified"
    assert result.refund == result.outcome == "uncertain"
    assert write_count(dispatched) == 1


def test_unmatched_reason_does_not_attribute_cancellation(agent, dispatched):
    observe(agent, dispatched, "Error: Timeout", error=True)
    reply = observe(agent, dispatched, record(cancel_reason="ordered by mistake"))
    assert dispatched.order_details.status == "cancelled"
    assert dispatched.execution_result.cancellation == "uncertain"
    assert dispatched.execution_result.refund == "verified"
    assert "couldn't verify the requested cancellation" in reply.content


def test_identical_payments_require_two_matching_refunds(agent, presented):
    presented.order_details = presented.order_details.model_copy(
        update={"payment_history": (PAYMENT, PAYMENT)}
    )
    approve(agent, presented)
    ledger = [PAYMENT.model_dump(), PAYMENT.model_dump(), REFUND.model_dump()]
    observe(agent, presented, record(payment_history=ledger))
    assert presented.execution_result.refund == "uncertain"
    ledger.append(REFUND.model_dump())
    observe(agent, presented, record(payment_history=ledger))
    assert (
        presented.execution_result.refund
        == presented.execution_result.outcome
        == "verified"
    )
    assert write_count(presented) == 1


def test_verification_retry_rechecks_session(agent, dispatched):
    observe(agent, dispatched, "Error: Timeout", error=True)
    dispatched.session_customer_id = "different_customer"
    reply = observe(agent, dispatched, "Error: Timeout", error=True)
    assert not reply.tool_calls and dispatched.pending_tool_call is None
    assert dispatched.termination_reason == "failed"
    assert dispatched.retry_count == 0 and write_count(dispatched) == 1


def test_withdrawal_during_recovery_still_reconciles_dispatched_write(
    agent, dispatched
):
    observe(agent, dispatched, "Error: Timeout", error=True)
    apply_objective_change(
        dispatched,
        UpdateObjective(decision_type="update_objective", change="withdraw_request"),
    )
    reply = observe(agent, dispatched, record(payment_history=[PAYMENT.model_dump()]))
    assert dispatched.termination_reason == "cancelled"
    assert dispatched.execution_result.cancellation == "verified"
    assert dispatched.execution_result.refund == "uncertain"
    assert "marked as cancelled" in reply.content and not reply.tool_calls
    assert write_count(dispatched) == 1


def test_partial_context_before_recovery_is_grounded(agent, dispatched):
    from retail_agent.context import build_context
    from retail_agent.orchestrator import receive_message

    write = dispatched.pending_tool_call
    with pytest.raises(ValueError):
        build_context(dispatched, agent.domain_policy, agent.tools)
    receive_message(
        ToolMessage(
            role="tool",
            id=write.call_id,
            error=False,
            content=record(payment_history=[PAYMENT.model_dump()]),
        ),
        dispatched,
    )
    context = build_context(dispatched, agent.domain_policy, agent.tools)
    facts = json.loads(context.messages[1]["content"])["verified"]
    assert facts == {
        "order_id": "#A",
        "order_status": "cancelled",
        "outcome": "uncertain",
        "cancellation": "verified",
        "refund": "uncertain",
    }
    assert [t["function"]["name"] for t in context.tools] == ["respond"]
    assert write.call_id not in repr(context)
    assert PAYMENT.payment_method_id not in repr(context)
    partial = dispatched.execution_result
    dispatched.execution_result = partial.model_copy(update={"outcome": "verified"})
    with pytest.raises(ValueError):
        build_context(dispatched, agent.domain_policy, agent.tools)
    dispatched.execution_result = partial
    dispatched.order_details = write.before
    with pytest.raises(ValueError):
        build_context(dispatched, agent.domain_policy, agent.tools)


def test_rejected_write_investigation_does_not_expose_stale_proposal(agent, dispatched):
    from retail_agent.context import build_context

    observe(
        agent, dispatched, "Error: Non-pending order cannot be cancelled", error=True
    )
    context = build_context(dispatched, agent.domain_policy, agent.tools)
    data = json.loads(context.messages[1]["content"])
    assert "order" not in data["verified"] and "proposal" not in data
    assert "order_details" in data["objective"]["missing"]
    assert (
        dispatched.validation_result is None and len(dispatched.validation_history) == 1
    )


def test_partial_effects_survive_exhausted_read_retries(agent, dispatched):
    write = dispatched.pending_tool_call
    observe(agent, dispatched, record(payment_history=[PAYMENT.model_dump()]))
    observe(agent, dispatched, "Error: Timeout", error=True)
    assert dispatched.pending_tool_call.verification_for == write.call_id
    reply = observe(agent, dispatched, "Error: Timeout", error=True)
    assert dispatched.order_details.call_id == write.call_id
    assert dispatched.execution_result.outcome == "uncertain"
    assert (
        dispatched.termination_reason == "failed" and not dispatched.completed_actions
    )
    assert "marked as cancelled" in reply.content and "couldn't verify" in reply.content
    assert dispatched.retry_count == write_count(dispatched) == 1


def test_identity_reset_during_recovery_withholds_late_result(agent, dispatched):
    observe(agent, dispatched, "Error: Timeout", error=True)
    apply_objective_change(
        dispatched,
        UpdateObjective(decision_type="update_objective", change="identity_changed"),
    )
    assert dispatched.pending_tool_call.stale
    reply = observe(agent, dispatched, record())
    assert dispatched.order_details is None and dispatched.pending_tool_call is None
    assert dispatched.execution_result.outcome == "uncertain"
    assert not dispatched.completed_actions and write_count(dispatched) == 1
    assert "#A" not in reply.content and "has been cancelled" not in reply.content


def test_late_duplicate_during_retry_cannot_override_latest_evidence(agent, dispatched):
    write = dispatched.pending_tool_call
    observe(agent, dispatched, record(payment_history=[PAYMENT.model_dump()]))
    first = dispatched.pending_tool_call
    observe(agent, dispatched, "Error: Timeout", error=True)
    retry = dispatched.pending_tool_call
    observe(agent, dispatched, record(), source=first.call_id)
    assert dispatched.pending_tool_call == retry
    assert dispatched.order_details.call_id == write.call_id
    assert dispatched.execution_result.refund == "uncertain"
    assert dispatched.retry_count == 1 and not dispatched.completed_actions
    observe(agent, dispatched, record())
    assert dispatched.order_details.call_id == retry.call_id
    assert dispatched.execution_result.refund == "verified"
    assert len(dispatched.completed_actions) == write_count(dispatched) == 1
