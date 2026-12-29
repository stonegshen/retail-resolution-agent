"""Exercise state changes with synthetic evidence and no live model calls."""

import pytest
from pydantic import ValidationError
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

from retail_agent.llm import InterpretConfirmation, UpdateObjective
from retail_agent.orchestrator import (
    apply_confirmation,
    apply_objective_change,
    handle_message,
    render_confirmation,
    replace_proposal,
)
from retail_agent.state import (
    CancellationAction,
    CustomerDetails,
    ExecutionResult,
    IdentityEvidence,
    OrderDetails,
    Payment,
    PendingToolCall,
    Presentation,
    ValidationResult,
    WorkflowError,
    WorkflowState,
)
from retail_agent.validation import matches_presentation

ACTION = CancellationAction(
    name="cancel_pending_order", order_id="#A", reason="ordered by mistake"
)
CHANGED = CancellationAction(
    name="cancel_pending_order", order_id="#A", reason="no longer needed"
)
EMITTED = PendingToolCall(call_id="write-1", call=ACTION)


def interpretation(value="approved", proposal=0, reply=1):
    return InterpretConfirmation(
        decision_type="interpret_confirmation",
        interpretation=value,
        proposal_index=proposal,
        reply_index=reply,
    )


def change(state, event, **kwargs):
    apply_objective_change(
        state, UpdateObjective(decision_type="update_objective", change=event, **kwargs)
    )


@pytest.fixture
def presented():
    proposal = Presentation(
        action=ACTION, proposal_index=0, question=render_confirmation(ACTION)
    )
    return WorkflowState(
        status="active",
        stage="investigate",
        step_count=8,
        identity=IdentityEvidence(customer_id="u1", call_id="lookup"),
        customer_details=CustomerDetails(
            customer_id="u1", call_id="profile", order_ids=("#A", "#B")
        ),
        intent="cancel",
        target_order_id="#A",
        order_details=OrderDetails(
            call_id="order",
            order_id="#A",
            user_id="u1",
            status="pending",
            item_ids=("item", "item"),
            payment_history=(
                Payment(
                    transaction_type="payment", payment_method_id="card", amount=25.0
                ),
            ),
        ),
        proposed_action=ACTION,
        presentation=proposal,
        conversation_history=[
            AssistantMessage.text(proposal.question),
            UserMessage.text("Yes, please."),
        ],
        tool_call_history=[ToolMessage(role="tool", id="lookup", content="u1")],
    )


@pytest.fixture
def approved(presented):
    apply_confirmation(presented, interpretation())
    presented.stage = "execute_and_verify"
    presented.validation_result = ValidationResult(action=ACTION, errors=())
    return presented


def test_default_state_and_assignment_constraints():
    state = WorkflowState()
    assert not state.authenticated and not state.order_verified
    assert state.customer_id is None and state.intent is None
    assert state.missing_information == [] and state.completed_actions == []
    assert state.pending_tool_call is None and state.confirmed_action is None
    assert state.retry_count == 0
    for field, value in [
        ("step_count", -1),
        ("retry_count", -1),
        ("status", "completed"),
        ("stage", "other"),
        ("termination_reason", "finished"),
    ]:
        with pytest.raises(ValidationError):
            setattr(state, field, value)
    for flag in ["authenticated", "order_verified", "customer_id"]:
        with pytest.raises(AttributeError):
            setattr(state, flag, True)


def test_ownership_tracks_both_ids(presented):
    assert presented.authenticated and presented.order_verified
    presented.target_order_id = "#B"
    assert not presented.order_verified
    presented.target_order_id = "#A"
    presented.identity = IdentityEvidence(customer_id="u2", call_id="another-lookup")
    assert not presented.order_verified
    with pytest.raises(ValueError):
        apply_confirmation(presented, interpretation())


def test_exact_approval_is_immutable_and_does_not_validate_or_emit(presented):
    apply_confirmation(presented, interpretation())
    approval = presented.confirmed_action
    assert approval.action == ACTION and matches_presentation(presented, approval)
    assert presented.validation_result is None and presented.pending_tool_call is None
    with pytest.raises(ValidationError):
        approval.action.reason = "no longer needed"
    with pytest.raises(ValidationError):
        EMITTED.call.order_id = "#B"


@pytest.mark.parametrize(
    "invalid",
    [
        "unpresented",
        "changed",
        "wrong_role",
        "stale",
        "wrong_prompt",
        "wrong_reply",
        "different_text",
        "blank_reply",
    ],
)
def test_approval_requires_current_presentation_and_customer_reply(presented, invalid):
    if invalid == "unpresented":
        presented.presentation = None
    elif invalid == "changed":
        presented.proposed_action = CHANGED
    elif invalid == "wrong_role":
        presented.conversation_history[1] = AssistantMessage.text("Approved")
    elif invalid == "stale":
        presented.conversation_history.append(UserMessage.text("Wait."))
    elif invalid == "different_text":
        presented.conversation_history[0] = AssistantMessage.text(
            "Check another order?"
        )
    elif invalid == "blank_reply":
        presented.conversation_history[1] = UserMessage.text(" ")
    decision = interpretation(
        proposal=2 if invalid == "wrong_prompt" else 0,
        reply=3 if invalid == "wrong_reply" else 1,
    )
    with pytest.raises(ValueError):
        apply_confirmation(presented, decision)
    assert presented.confirmed_action is None and presented.validation_result is None


@pytest.mark.parametrize("value", ["ambiguous", "withdrawn", "rejected"])
def test_non_approval_requires_fresh_presentation(approved, value):
    apply_confirmation(approved, interpretation(value))
    assert approved.order_verified and approved.proposed_action == ACTION
    assert approved.stage == "investigate" and approved.missing_information == [
        "confirmation"
    ]
    assert approved.presentation is None and approved.confirmed_action is None
    assert approved.validation_result is None
    with pytest.raises(ValueError):
        apply_confirmation(approved, interpretation())


def test_changed_reason_resets_action_only(approved):
    approved.retry_count = 2
    approved.last_error = WorkflowError(code="failure", message="Failed")
    approved.execution_result = ExecutionResult(emitted=EMITTED, outcome="failed")
    replace_proposal(approved, CHANGED)
    assert approved.proposed_action == CHANGED and approved.confirmed_action is None
    assert approved.presentation is None and approved.validation_result is None
    assert approved.execution_result is None and approved.last_error is None
    assert approved.retry_count == 0 and approved.step_count == 8
    assert approved.stage == "investigate" and approved.order_verified


def test_unchanged_objective_does_not_erase_evidence(approved):
    before = approved.model_dump()
    change(approved, "set_order", order_id="#A")
    change(approved, "set_intent", intent="cancel")
    replace_proposal(approved, ACTION)
    assert approved.model_dump() == before


@pytest.mark.parametrize(
    "event,fields,target",
    [
        ("identity_changed", {}, None),
        ("set_order", {"order_id": "#B"}, "#B"),
        ("set_intent", {"intent": "unsupported"}, None),
        ("correct_order", {}, "#A"),
    ],
)
def test_invalidate_dependent_state_preserving_pending_call(
    approved, event, fields, target
):
    approved.pending_tool_call = EMITTED
    change(approved, event, **fields)
    assert approved.pending_tool_call == EMITTED
    assert (
        approved.proposed_action
        is approved.confirmed_action
        is approved.validation_result
        is None
    )
    assert approved.target_order_id == target and approved.order_details is None
    assert not approved.order_verified
    assert approved.step_count == 8 and len(approved.conversation_history) == 2
    assert len(approved.tool_call_history) == 1
    if event == "identity_changed":
        assert approved.stage == "identify" and not approved.authenticated
        assert approved.customer_details is None and approved.intent == "cancel"
    else:
        assert approved.stage == "investigate" and approved.authenticated
        assert approved.customer_details.customer_id == "u1"


def test_unresolved_outcome_survives_new_objective(approved):
    result = ExecutionResult(emitted=EMITTED, outcome="uncertain")
    approved.execution_result = result
    change(approved, "set_order", order_id="#B")
    assert approved.execution_result == result
    assert approved.completed_actions == []


def test_verified_outcome_archived_once(approved):
    result = ExecutionResult(
        emitted=EMITTED,
        outcome="verified",
        order=approved.order_details.model_copy(
            update={"status": "cancelled", "cancel_reason": ACTION.reason}
        ),
    )
    approved.execution_result = result
    change(approved, "set_order", order_id="#B")
    change(approved, "correct_order")
    assert approved.execution_result is None
    assert approved.completed_actions == [result]


@pytest.mark.parametrize("pending", [None, EMITTED])
def test_whole_request_withdrawal_cannot_reactivate(approved, pending):
    approved.pending_tool_call = pending
    change(approved, "withdraw_request")
    assert (
        approved.status == "terminated" and approved.termination_reason == "cancelled"
    )
    assert approved.resolution and approved.pending_tool_call == pending
    assert (
        approved.proposed_action
        is approved.confirmed_action
        is approved.validation_result
        is None
    )
    assert approved.authenticated and approved.order_verified
    before = approved.model_dump()
    with pytest.raises(ValueError):
        replace_proposal(approved, ACTION)
    reply, state = handle_message(UserMessage.text("Try again"), approved)
    assert reply.tool_calls is None and state.model_dump() == before


def test_first_intent_keeps_the_selected_order(presented):
    state = WorkflowState(
        status="active", stage="investigate", identity=presented.identity
    )
    change(state, "set_order", order_id="#A")
    change(state, "set_intent", intent="cancel")
    assert state.target_order_id == "#A"
    assert "order_details" in state.missing_information
    assert not state.order_verified


def test_approval_cannot_be_applied_outside_investigation(presented):
    presented.stage = "identify"
    with pytest.raises(ValueError):
        apply_confirmation(presented, interpretation())
    assert presented.confirmed_action is None


def test_replacement_cannot_silently_switch_orders(presented):
    other = CancellationAction(
        name="cancel_pending_order", order_id="#B", reason=ACTION.reason
    )
    with pytest.raises(ValueError):
        replace_proposal(presented, other)
    assert presented.target_order_id == "#A" and presented.proposed_action == ACTION


def test_action_snapshot_survives_a_round_trip(approved):
    approved.pending_tool_call = EMITTED
    restored = WorkflowState.model_validate_json(approved.model_dump_json())
    assert restored.pending_tool_call == EMITTED
    assert restored.order_details.item_ids == ("item", "item")
    assert restored.order_verified and restored.validation_result.valid
    assert matches_presentation(restored, restored.confirmed_action)
