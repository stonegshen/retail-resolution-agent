"""Check the model boundary without a provider or benchmark task."""

import pytest

from retail_agent.validation import parse_decision

LOOKUP = {"name": "find_user_id_by_email", "email": "shopper@example.org"}
ORDER = {"name": "get_order_details", "order_id": "#A"}
CANCEL = {
    "name": "cancel_pending_order",
    "order_id": "#A",
    "reason": "no longer needed",
}
BOTH = {"identify", "investigate"}


@pytest.mark.parametrize(
    "stage", ["identify", "investigate", "validate", "execute_and_verify"]
)
@pytest.mark.parametrize(
    "kind,fields,allowed",
    [
        ("request_tool", {"call": LOOKUP}, {"identify"}),
        ("request_tool", {"call": ORDER}, {"investigate"}),
        (
            "request_information",
            {"field": "identity"},
            {"identify"},
        ),
        ("request_information", {"field": "reason"}, {"investigate"}),
        ("request_information", {"field": "order_id"}, {"investigate"}),
        ("request_information", {"field": "intent"}, {"investigate"}),
        ("respond", {"kind": "order_not_pending"}, {"investigate"}),
        ("respond", {"kind": "clarify"}, BOTH),
        ("update_objective", {"change": "set_intent", "intent": "cancel"}, BOTH),
        ("propose_action", {"action": CANCEL}, {"investigate"}),
        (
            "interpret_confirmation",
            {"interpretation": "approved", "proposal_index": 2, "reply_index": 3},
            {"investigate"},
        ),
        ("respond", {"kind": "acknowledge"}, BOTH | {"execute_and_verify"}),
        (
            "suggest_escalation",
            {"reason": "Outside scope", "summary": "Needs a specialist"},
            BOTH,
        ),
    ],
)
def test_stage_decision_contract(stage, kind, fields, allowed):
    payload = {"decision_type": kind, **fields}
    if stage in allowed:
        assert parse_decision(stage, payload).decision_type == kind
    else:
        with pytest.raises(ValueError):
            parse_decision(stage, payload)


@pytest.mark.parametrize(
    "key",
    [
        "authenticated",
        "customer_id",
        "order_verified",
        "confirmed_action",
        "validation_result",
        "execution_result",
        "stage",
        "status",
        "state_patch",
    ],
)
def test_decision_cannot_set_workflow_fields(key):
    with pytest.raises(ValueError):
        parse_decision(
            "identify", {"decision_type": "respond", "kind": "acknowledge", key: True}
        )


@pytest.mark.parametrize(
    "payload",
    [
        [],
        [{"decision_type": "respond", "message": "Hello"}],
        {"decision_type": "execute"},
        {"decision_type": "respond", "message": "  "},
        {
            "decision_type": "request_information",
            "question": "Email?",
            "missing_fields": [],
        },
        {"decision_type": "update_objective", "change": "set_order"},
        {
            "decision_type": "update_objective",
            "change": "withdraw_request",
            "intent": "cancel",
        },
        {
            "decision_type": "interpret_confirmation",
            "interpretation": "approved",
            "proposal_index": 0,
        },
        {
            "decision_type": "interpret_confirmation",
            "interpretation": "approved",
            "proposal_index": -1,
            "reply_index": 0,
        },
        {"decision_type": "request_tool", "call": CANCEL},
        {
            "decision_type": "request_tool",
            "call": {"name": "transfer_to_human_agents", "summary": "Help"},
        },
        {"decision_type": "request_tool", "call": {**ORDER, "order_id": 123}},
        {"decision_type": "request_tool", "call": {**ORDER, "extra": True}},
        {"decision_type": "propose_action", "action": {**CANCEL, "reason": "unknown"}},
        {"decision_type": "propose_action", "action": {**CANCEL, "order_id": " "}},
        {"decision_type": "propose_action", "action": {**CANCEL, "confirmed": True}},
    ],
)
def test_invalid_or_privileged_payload_rejected(payload):
    with pytest.raises(ValueError):
        parse_decision("investigate", payload)


def test_zip_is_required_and_preserved_as_text():
    call = {
        "name": "find_user_id_by_name_zip",
        "first_name": "A",
        "last_name": "B",
        "zip": "02108",
    }
    decision = parse_decision(
        "identify", {"decision_type": "request_tool", "call": call}
    )
    assert decision.call.zip == "02108"
    for bad in ["", "  ", 2108]:
        with pytest.raises(ValueError):
            parse_decision(
                "identify",
                {"decision_type": "request_tool", "call": {**call, "zip": bad}},
            )
