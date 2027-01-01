"""Exercise the stage contract and installed provider stack without external calls."""

import json
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import httpx
import litellm
import pytest
from jsonschema import Draft202012Validator
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment
from tau2.user.user_simulator import UserSimulator

from retail_agent.context import build_context
from retail_agent.llm import ProposeAction, RequestTool, Respond, parse_response
from retail_agent.model import DEFAULT_MODEL, chat_options, model_name
from retail_agent.orchestrator import render_confirmation, request_decision
from retail_agent.state import (
    CancellationAction,
    Confirmation,
    CustomerDetails,
    ExecutionResult,
    IdentityEvidence,
    OrderDetails,
    Payment,
    PendingToolCall,
    Presentation,
    WorkflowError,
    WorkflowState,
)
from retail_agent.validation import parse_decision

EMAIL = "alex@example.org"
LOOKUP = "find_user_id_by_email"
POLICY = "PUBLIC_POLICY_MARKER"
CANCEL = CancellationAction(
    name="cancel_pending_order", order_id="#A", reason="no longer needed"
)
EMITTED = PendingToolCall(call_id="PRIVATE_ID", call=CANCEL)
TEXT = json.dumps({"decision": {"decision_type": "respond", "kind": "acknowledge"}})
CALL = {
    "type": "function",
    "id": "provider-id",
    "function": {"name": LOOKUP, "arguments": json.dumps({"email": EMAIL})},
}


def test_benchmark_customer_and_reference_requests(monkeypatch):
    monkeypatch.delenv("RETAIL_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    runner = run_path(str(Path(__file__).parents[1] / "scripts/run_cancellation.py"))
    config = runner["run_config"](reference=True)
    assert config.agent == "llm_agent"
    assert runner["run_config"]().agent == "retail_resolution_agent"
    requests = []

    def send(client, request, **kwargs):
        assert request.url.host == "api.openai.com"
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "offline",
                "model": DEFAULT_MODEL,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Hello."},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    customer = UserSimulator(
        instructions="Ask to cancel an order.",
        llm=config.llm_user,
        llm_args=config.llm_args_user,
    )
    reference = LLMAgent(
        tools=get_environment().get_tools(),
        domain_policy=POLICY,
        llm=config.llm_agent,
        llm_args=config.llm_args_agent,
    )
    customer_reply, _ = customer.generate_next_message(
        AssistantMessage.text("How can I help?"), customer.get_init_state()
    )
    agent_reply, _ = reference.generate_next_message(
        UserMessage.text("Please cancel my order."), reference.get_init_state()
    )
    assert len(requests) == 2
    for body in requests:
        assert body["model"] == DEFAULT_MODEL
        assert body["reasoning_effort"] == "none" and body["temperature"] == 0
        assert "allowed_openai_params" not in body
    for reply in (customer_reply, agent_reply):
        assert reply.usage == {"prompt_tokens": 100, "completion_tokens": 20}
        assert reply.cost == pytest.approx(0.00002)


def test_explicit_model_override_uses_its_compatible_options(monkeypatch):
    monkeypatch.setenv("RETAIL_MODEL", " gpt-4.1-mini ")
    assert model_name() == "gpt-4.1-mini"
    assert chat_options(model_name()) == {"temperature": 0}


@pytest.fixture(scope="module")
def tools():
    return get_environment().get_tools()


@pytest.fixture
def identifying():
    return WorkflowState(
        status="active",
        conversation_history=[
            AssistantMessage.text("Welcome!"),
            UserMessage.text(EMAIL),
        ],
    )


@pytest.fixture
def investigating(identifying):
    state = identifying
    state.stage = "investigate"
    state.intent = "cancel"
    state.identity = IdentityEvidence(call_id="PRIVATE_ID", customer_id="user")
    state.customer_details = CustomerDetails(
        call_id="PRIVATE_ID", customer_id="user", order_ids=("#A",)
    )
    state.target_order_id = "#A"
    state.order_details = OrderDetails(
        call_id="PRIVATE_ID",
        order_id="#A",
        user_id="user",
        item_ids=("item", "item"),
        status="pending",
        payment_history=(),
    )
    return state


def response(content=None, calls=None, finish=None, **kwargs):
    return litellm.ModelResponse(
        model=DEFAULT_MODEL,
        choices=[
            {
                "index": 0,
                "finish_reason": finish or ("tool_calls" if calls else "stop"),
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                    **kwargs,
                },
            }
        ],
    )


def function_call(name, **arguments):
    return {**CALL, "function": {"name": name, "arguments": json.dumps(arguments)}}


ACK = function_call("respond", kind="acknowledge")
OBJECTIVE_FUNCTIONS = {
    "set_intent",
    "set_order",
    "identity_changed",
    "dispute_order_details",
    "withdraw_request",
}
IDENTIFY = {
    "respond",
    "request_information",
    "suggest_escalation",
} | OBJECTIVE_FUNCTIONS
NO_ORDER_EVIDENCE = IDENTIFY - {"set_order", "dispute_order_details"}
INVESTIGATE = IDENTIFY | {"propose_action", "interpret_confirmation"}


def names(context):
    return {t["function"]["name"] for t in context.tools}


def data(context):
    return json.loads(context.messages[1]["content"])


def test_identify_filters_and_preserves_history(identifying, tools):
    state = identifying
    state.tool_call_history.append(
        ToolMessage(role="tool", id="x", content="PRIVATE_TRACE")
    )
    state.last_error = WorkflowError(code="read_failed", message="PRIVATE_ERROR")
    state.resolution = "PRIVATE_RESOLUTION"
    before = state.model_dump()
    context = build_context(state, POLICY, tools)
    assert state.model_dump() == before
    assert "PRIVATE" not in repr(context) and POLICY not in repr(context)
    assert EMAIL not in context.messages[0]["content"]
    assert data(context)["conversation"] == [
        {"index": 0, "role": "assistant", "text": "Welcome!"},
        {"index": 1, "role": "user", "text": EMAIL},
    ]
    assert data(context)["read_error"] == "read_failed"
    assert names(context) == NO_ORDER_EVIDENCE | {LOOKUP}


def test_identity_boundary_drops_previous_turns_without_renumbering(identifying, tools):
    identifying.identity_history_start = 2
    identifying.conversation_history.append(UserMessage.text("Different account"))
    context = build_context(identifying, POLICY, tools)
    assert EMAIL not in repr(context) and names(context) == NO_ORDER_EVIDENCE
    assert data(context)["conversation"][0]["index"] == 2


def test_investigation_shows_authorized_facts_and_presentation(investigating, tools):
    state = investigating
    state.proposed_action = CANCEL
    state.presentation = Presentation(
        action=CANCEL, proposal_index=2, question=render_confirmation(CANCEL)
    )
    state.conversation_history.extend(
        [AssistantMessage.text(state.presentation.question), UserMessage.text("Yes")]
    )
    state.confirmed_action = Confirmation(
        action=CANCEL, proposal_index=2, reply_index=3
    )
    context = build_context(state, POLICY, tools)
    assert POLICY in context.messages[0]["content"] and "PRIVATE" not in repr(context)
    assert data(context)["verified"]["order"]["item_ids"] == ["item", "item"]
    assert data(context)["proposal"] == CANCEL.model_dump()
    assert (
        data(context)["proposal_index"] == 2
        and data(context)["approval_reply_index"] == 3
    )
    assert names(context) == (
        INVESTIGATE
        - {
            "request_information",
            "interpret_confirmation",
            "set_order",
            "set_intent",
            "dispute_order_details",
        }
    ) | {
        "get_item_details",
    }


@pytest.mark.parametrize("mismatch", ["customer", "order", "owner", "target"])
def test_inconsistent_order_never_enters_context(investigating, tools, mismatch):
    state = investigating
    state.proposed_action = CANCEL
    if mismatch == "customer":
        state.customer_details = state.customer_details.model_copy(
            update={"customer_id": "PRIVATE"}
        )
    elif mismatch == "target":
        state.target_order_id = "#B"
    else:
        key = "user_id" if mismatch == "owner" else "order_id"
        state.order_details = state.order_details.model_copy(update={key: "PRIVATE"})
    context = build_context(state, POLICY, tools)
    assert "PRIVATE" not in repr(context)
    assert "order" not in data(context)["verified"] and "proposal" not in data(context)


def test_outcome_requires_evidence_and_only_exposes_response(investigating, tools):
    state = investigating
    state.stage = "execute_and_verify"
    state.execution_result = ExecutionResult(
        emitted=EMITTED, outcome="verified", order=state.order_details
    )
    with pytest.raises(ValueError):
        build_context(state, POLICY, tools)
    payment = Payment(
        transaction_type="payment", payment_method_id="PRIVATE", amount=25.0
    )
    before = state.order_details.model_copy(update={"payment_history": (payment,)})
    order = before.model_copy(
        update={
            "status": "cancelled",
            "cancel_reason": CANCEL.reason,
            "payment_history": (
                payment,
                payment.model_copy(update={"transaction_type": "refund"}),
            ),
        }
    )
    state.order_details = order
    state.execution_result = ExecutionResult(
        emitted=EMITTED.model_copy(update={"before": before}),
        outcome="verified",
        order=order,
        cancellation="verified",
        refund="verified",
    )
    context = build_context(state, POLICY, tools)
    assert (
        names(context) == {"respond"}
        and POLICY not in repr(context)
        and "PRIVATE" not in repr(context)
    )
    assert data(context)["verified"] == {
        "outcome": "verified",
        "order_id": "#A",
        "order_status": "cancelled",
        "cancellation": "verified",
        "refund": "verified",
    }
    with pytest.raises(ValueError):
        parse_response(
            context,
            response(
                calls=[
                    function_call(
                        "update_objective",
                        change="withdraw_request",
                        intent=None,
                        order_id=None,
                    )
                ]
            ),
        )


@pytest.mark.parametrize(
    "change", ["validate", "pending", "terminated", "limit", "no_identity", "no_policy"]
)
def test_unavailable_context_never_calls_provider(investigating, tools, change):
    state = investigating
    if change == "validate":
        state.stage = "validate"
    elif change == "pending":
        state.pending_tool_call = EMITTED
    elif change == "terminated":
        state.status = "terminated"
    elif change == "limit":
        state.step_count = state.step_limit
    elif change == "no_identity":
        state.identity = None
    with (
        patch("retail_agent.llm.litellm.completion") as model,
        pytest.raises(ValueError),
    ):
        request_decision(state, "" if change == "no_policy" else POLICY, tools)
    model.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        response("not json"),
        response("{}"),
        response(TEXT, finish="length"),
        response(TEXT, [CALL]),
        response(calls=[CALL, CALL]),
        response(
            calls=[
                {
                    **CALL,
                    "function": {"name": "cancel_pending_order", "arguments": "{}"},
                }
            ]
        ),
        response(
            calls=[
                {
                    **CALL,
                    "function": {
                        "name": LOOKUP,
                        "arguments": '{"name":"get_order_details"}',
                    },
                }
            ]
        ),
        response(
            calls=[{**CALL, "function": {"name": LOOKUP, "arguments": '{"email":1}'}}]
        ),
        response(
            calls=[
                {
                    **CALL,
                    "function": {
                        "name": LOOKUP,
                        "arguments": '{"email":"a","email":"b"}',
                    },
                }
            ]
        ),
        response(
            json.dumps(
                {
                    "decision": {
                        "decision_type": "request_tool",
                        "call": {"name": LOOKUP, "email": EMAIL},
                    }
                }
            )
        ),
        response(
            json.dumps({"decision": {"decision_type": "respond", "message": "   "}})
        ),
        response(
            json.dumps(
                {
                    "decision": {
                        "decision_type": "respond",
                        "message": "Hi",
                        "authenticated": True,
                    }
                }
            )
        ),
        response(
            json.dumps(
                {
                    "decision": {
                        "decision_type": "propose_action",
                        "action": CANCEL.model_dump(),
                    }
                }
            )
        ),
    ],
)
def test_reject_invalid_or_ambiguous_output(identifying, tools, invalid):
    with pytest.raises(ValueError):
        parse_response(build_context(identifying, POLICY, tools), invalid)


def test_inert_proposal_leaves_authorization_untouched(investigating, tools):
    output = response(
        calls=[function_call("propose_action", action=CANCEL.model_dump())]
    )
    with patch("retail_agent.llm.litellm.completion", return_value=output):
        decision = request_decision(investigating, POLICY, tools)
    assert isinstance(decision, ProposeAction) and decision.action == CANCEL
    assert (
        investigating.proposed_action
        is investigating.pending_tool_call
        is investigating.confirmed_action
        is None
    )


def test_retry_sanitizes_feedback_and_keeps_metrics(identifying, tools):
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[response("PRIVATE_BAD"), response(calls=[ACK])],
    ) as model:
        decision = request_decision(identifying, POLICY, tools)
    assert isinstance(decision, Respond) and identifying.last_error is None
    assert identifying.step_count == 2 and identifying.retry_count == 0
    assert [r.error for r in identifying.inferences] == ["invalid_output", None]
    assert (
        identifying.inferences[0].cost_usd
        is identifying.inferences[0].prompt_tokens
        is None
    )
    assert "PRIVATE_BAD" not in repr(model.call_args) + identifying.model_dump_json()
    assert "invalid_output" in model.call_args.kwargs["messages"][1]["content"]


@pytest.mark.parametrize(("limit", "attempts"), [(1, 1), (50, 2)])
def test_invalid_output_is_bounded(identifying, tools, limit, attempts):
    identifying.step_limit = limit
    with patch(
        "retail_agent.llm.litellm.completion", return_value=response("{}")
    ) as model:
        assert request_decision(identifying, POLICY, tools) is None
    assert (
        model.call_count == attempts and identifying.last_error.code == "invalid_output"
    )
    assert identifying.pending_tool_call is None


@pytest.mark.parametrize(
    ("name", "args"),
    [
        (LOOKUP, {"email": EMAIL}),
        (
            "find_user_id_by_name_zip",
            {"first_name": "Alex", "last_name": "Lee", "zip": "01234"},
        ),
        ("get_order_details", {"order_id": "#A"}),
        ("get_item_details", {"item_id": "item"}),
        ("get_product_details", {"product_id": "prod"}),
        ("request_information", {"field": "identity"}),
        ("set_intent", {"intent": "cancel"}),
        ("set_order", {"order_id": "#A"}),
        ("identity_changed", {}),
        ("dispute_order_details", {}),
        ("withdraw_request", {}),
        ("propose_action", {"action": CANCEL.model_dump()}),
        (
            "interpret_confirmation",
            {"interpretation": "approved", "proposal_index": 4, "reply_index": 5},
        ),
        ("respond", {"kind": "acknowledge"}),
        ("suggest_escalation", {"reason": "Other", "summary": "Customer needs help"}),
    ],
)
def test_mock_http_round_trip(investigating, tools, monkeypatch, name, args):
    """Serialize native functions through both installed clients without network access."""
    # The investigating fixture builds on identifying. Start from an independent state.
    if name in IDENTIFY - {"dispute_order_details"} or name.startswith("find_"):
        text = {
            "find_user_id_by_name_zip": "Alex Lee 01234",
            "request_information": "How do I verify my identity?",
            "set_order": "I meant order #A.",
        }.get(name, EMAIL)
        state = WorkflowState(
            status="active", conversation_history=[UserMessage.text(text)]
        )
    else:
        state = investigating
        state.order_details = state.order_details.model_copy(
            update={"product_ids": ("prod",)}
        )
    if name == "get_order_details":
        state.order_details = None
    if name == "interpret_confirmation":
        state.proposed_action = CANCEL
        question = render_confirmation(CANCEL)
        state.conversation_history.extend(
            [
                UserMessage.text("Cancel #A"),
                AssistantMessage.text("Why?"),
                AssistantMessage.text(question),
                UserMessage.text("Yes."),
            ]
        )
        state.presentation = Presentation(
            action=CANCEL, question=question, proposal_index=4
        )
    initial = state.model_dump()
    upstream = json.dumps([t.openai_schema for t in tools], sort_keys=True)
    expected_tools = build_context(
        state, POLICY, tools, first_customer_decision=True
    ).tools
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    monkeypatch.delenv("RETAIL_MODEL", raising=False)
    requests = []

    def send(client, request, **kwargs):
        assert request.url.host == "api.openai.com"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        requests.append(body)
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [function_call(name, **args)],
        }
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "offline",
                "model": f"{DEFAULT_MODEL}-test-snapshot",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": message,
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 60},
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    decision = request_decision(state, POLICY, tools, first_customer_decision=True)
    (body,) = requests
    assert body["parallel_tool_calls"] is False and body["tool_choice"] == "required"
    assert "response_format" not in body
    assert body["model"] == DEFAULT_MODEL
    assert body["temperature"] == 0 and body["max_completion_tokens"] == 512
    assert body["reasoning_effort"] == "none" and "max_tokens" not in body
    assert "allowed_openai_params" not in body
    assert body["tools"] == expected_tools
    assert json.dumps([t.openai_schema for t in tools], sort_keys=True) == upstream
    schemas = {
        t["function"]["name"]: t["function"]["parameters"] for t in body["tools"]
    }
    assert len(schemas) == len(body["tools"])
    assert (
        not {
            "request_tool",
            "update_objective",
            "cancel_pending_order",
            "transfer_to_human_agents",
        }
        & schemas.keys()
    )
    for tool in body["tools"]:
        check_strict(tool)
        function = tool["function"]
        if function["name"] in INVESTIGATE:
            assert function["description"].strip()
    Draft202012Validator(schemas[name]).validate(args)
    change = "correct_order" if name == "dispute_order_details" else name
    payload = (
        {"decision_type": "update_objective", "change": change, **args}
        if name in OBJECTIVE_FUNCTIONS
        else {"decision_type": name, **args}
        if name in INVESTIGATE
        else {"decision_type": "request_tool", "call": {"name": name, **args}}
    )
    assert decision == parse_decision(state.stage, payload)
    assert state.model_dump(exclude={"inferences", "step_count"}) == {
        k: v for k, v in initial.items() if k not in {"inferences", "step_count"}
    }
    (record,) = state.inferences
    assert record.decision_type == decision.decision_type
    assert (
        record.prompt_tokens == 100
        and record.completion_tokens == 20
        and record.latency_seconds >= 0
    )
    assert record.model == DEFAULT_MODEL
    assert record.cost_usd == pytest.approx(0.0000146)
    assert not state.tool_call_history and state.pending_tool_call is None


def test_unadvertised_read_cannot_be_requested(identifying):
    context = build_context(identifying, POLICY, [])
    with pytest.raises(ValueError):
        parse_response(context, response(calls=[CALL]))


def test_internal_only_provider_request_and_sanitized_error(identifying, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    requests = []

    def send(client, request, **kwargs):
        requests.append(json.loads(request.content))
        return httpx.Response(
            401,
            request=request,
            json={
                "error": {
                    "message": "PRIVATE_AUTH_ERROR",
                    "type": "invalid_request_error",
                }
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    assert request_decision(identifying, POLICY, []) is None
    (body,) = requests
    assert "response_format" not in body and body["tool_choice"] == "required"
    assert {t["function"]["name"] for t in body["tools"]} == NO_ORDER_EVIDENCE - {
        "request_information"
    }
    assert identifying.last_error.code == "provider_error"
    assert "PRIVATE_AUTH_ERROR" not in identifying.model_dump_json()
    assert identifying.inferences[0].cost_usd is None


def test_older_approval_is_not_projected_as_current(investigating, tools):
    state = investigating
    state.proposed_action = CANCEL
    state.presentation = Presentation(
        action=CANCEL, proposal_index=2, question=render_confirmation(CANCEL)
    )
    state.conversation_history.extend(
        [
            AssistantMessage.text(state.presentation.question),
            UserMessage.text("Yes"),
            UserMessage.text("Wait!"),
        ]
    )
    state.confirmed_action = Confirmation(
        action=CANCEL, proposal_index=2, reply_index=3
    )
    assert "approval_reply_index" not in data(build_context(state, POLICY, tools))


def check_strict(tool):
    assert tool["type"] == "function"
    function = tool["function"]
    assert function["strict"] is True
    schema = function["parameters"]
    Draft202012Validator.check_schema(schema)
    assert schema["type"] == "object" and "decision_type" not in schema["properties"]
    for node in [schema, *schema.get("$defs", {}).values()]:
        assert node["additionalProperties"] is False
        assert set(node["required"]) == set(node["properties"])
        assert all("default" not in prop for prop in node["properties"].values())


@pytest.mark.parametrize(
    ("stage", "variants"),
    [
        ("identify", NO_ORDER_EVIDENCE),
        ("investigate", INVESTIGATE - {"interpret_confirmation", "set_order"}),
        ("execute_and_verify", {"respond"}),
    ],
)
def test_strict_provider_schema_per_stage(investigating, tools, stage, variants):
    state = investigating
    state.stage = stage
    if stage == "identify":
        state.identity = None
        state.customer_details = None
        state.conversation_history = [UserMessage.text("How do I verify?")]
    if stage == "execute_and_verify":
        state.execution_result = ExecutionResult(
            emitted=EMITTED.model_copy(update={"before": state.order_details}),
            outcome="uncertain",
        )
        state.order_details = None
    with patch(
        "retail_agent.llm.litellm.completion", return_value=response(calls=[ACK])
    ) as model:
        assert isinstance(
            request_decision(state, POLICY, tools, first_customer_decision=True),
            Respond,
        )
    assert "response_format" not in model.call_args.kwargs
    functions = model.call_args.kwargs["tools"]
    assert {
        t["function"]["name"] for t in functions if t["function"]["name"] in INVESTIGATE
    } == variants
    choices = {}
    for tool in functions:
        check_strict(tool)
        props = tool["function"]["parameters"]["properties"]
        for key in ("kind", "field"):
            if key in props:
                choices[key] = set(props[key]["enum"])
                assert set(props) == {key}
    assert (
        choices
        == {
            "identify": {"field": {"identity"}, "kind": {"acknowledge", "clarify"}},
            "investigate": {
                "field": {"reason"},
                "kind": {"acknowledge", "clarify"},
            },
            "execute_and_verify": {"kind": {"acknowledge"}},
        }[stage]
    )


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (response("PRIVATE", [CALL]), "mixed_content"),
        (response(calls=[CALL, CALL]), "tool_count"),
        (response(calls=[CALL], finish="stop"), "tool_finish_reason"),
        (
            response(
                calls=[{**CALL, "function": {"name": "PRIVATE", "arguments": "{}"}}]
            ),
            "unadvertised_tool",
        ),
        (
            response('{"decision":{"decision_type":"PRIVATE"}}'),
            "tool_count",
        ),
    ],
)
def test_rejection_diagnostics_exclude_provider_data(identifying, tools, reply, reason):
    with patch("retail_agent.llm.litellm.completion", return_value=reply) as model:
        assert request_decision(identifying, POLICY, tools) is None
    assert model.call_count == 2
    assert [r.rejection for r in identifying.inferences] == [reason, reason]
    assert "PRIVATE" not in repr(identifying.inferences)
    assert EMAIL not in repr(identifying.inferences)
    assert not identifying.pending_tool_call


def test_identity_request_alongside_email_lookup_is_rejected(identifying, tools):
    """The 7.1 conflict remains invalid. Identity requests now use a function."""
    context = build_context(identifying, POLICY, tools)
    content = json.dumps(
        {"decision": {"decision_type": "request_information", "field": "identity"}}
    )
    assert "request_information" not in names(context)
    assert isinstance(parse_response(context, response(calls=[CALL])), RequestTool)
    mixed = response(content, [CALL], finish="tool_calls")
    with patch("retail_agent.llm.litellm.completion", return_value=mixed) as model:
        assert request_decision(identifying, POLICY, tools) is None
    assert model.call_count == 2
    assert [r.rejection for r in identifying.inferences] == ["mixed_content"] * 2
    assert not identifying.authenticated and identifying.pending_tool_call is None
    assert not identifying.tool_call_history


@pytest.mark.parametrize(
    "bad",
    [
        response(calls=[ACK, CALL]),
        response(calls=[ACK, ACK]),
        response(" ", [ACK]),
        response(calls=[ACK], refusal="Declined"),
        response(calls=[ACK], finish="length"),
        response(
            calls=[function_call("request_tool", call={"name": LOOKUP, "email": EMAIL})]
        ),
        response(calls=[function_call("request_information", field="reason")]),
        response(calls=[function_call("respond", kind="order_not_pending")]),
        response(
            calls=[
                function_call(
                    "respond", kind="clarify", decision_type="update_objective"
                )
            ]
        ),
        response(calls=[function_call("update_objective", change="withdraw_request")]),
        response(
            calls=[
                function_call(
                    "update_objective",
                    change="withdraw_request",
                    intent="cancel",
                    order_id=None,
                )
            ]
        ),
        response(
            calls=[
                function_call(
                    "interpret_confirmation",
                    interpretation="approved",
                    proposal_index=0,
                    reply_index=1,
                )
            ]
        ),
        response(calls=[function_call("propose_action", action=CANCEL.model_dump())]),
        response(calls=[function_call("transfer_to_human_agents", summary="Help")]),
        response(
            calls=[
                function_call(
                    "cancel_pending_order", order_id="#A", reason=CANCEL.reason
                )
            ]
        ),
        *[
            response(
                calls=[{**CALL, "function": {"name": "respond", "arguments": raw}}]
            )
            for raw in (
                '{"kind":"clarify","kind":"clarify"}',
                "{}{}",
                "[]",
                "null",
                '{"kind":2}',
            )
        ],
    ],
)
def test_unified_rejects_ambiguous_and_unauthorized_functions(identifying, tools, bad):
    with pytest.raises(ValueError):
        parse_response(build_context(identifying, POLICY, tools), bad)


@pytest.mark.parametrize(
    "name",
    [
        "cancel_pending_order",
        "transfer_to_human_agents",
        "unknown",
        "get_order_details",
        "propose_action",
    ],
)
def test_forged_advertisement_cannot_expand_stage_registry(identifying, tools, name):
    context = build_context(identifying, POLICY, tools)
    context.tools.append({"type": "function", "function": {"name": name}})
    with pytest.raises(ValueError, match="unregistered_function"):
        parse_response(context, response(calls=[function_call(name)]))


def test_provider_history_after_internal_decision_contains_no_orphan_calls(
    identifying, tools
):
    from retail_agent.orchestrator import handle_message

    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[
            response(calls=[function_call("set_intent", intent="cancel")]),
            response(calls=[CALL]),
        ],
    ) as model:
        reply, state = handle_message(
            UserMessage.text("Please cancel."), identifying, tools=tools, policy=POLICY
        )
    assert state.intent == "cancel" and len(state.inferences) == 2
    assert len(state.tool_call_history) == 1 and len(reply.tool_calls) == 1
    (call,) = reply.tool_calls
    assert call.name == LOOKUP and call.id != "provider-id"
    messages = model.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "provider-id" not in repr(messages)
    assert (
        json.loads(messages[1]["content"])["conversation"][-1]["text"]
        == "Please cancel."
    )


def schemas(state, tools, *, first_customer_decision=False):
    return {
        t["function"]["name"]: t["function"]["parameters"]
        for t in build_context(
            state, POLICY, tools, first_customer_decision=first_customer_decision
        ).tools
    }


def present_for_mask_test(state):
    question = render_confirmation(CANCEL)
    index = len(state.conversation_history)
    state.proposed_action = CANCEL
    state.presentation = Presentation(
        action=CANCEL, question=question, proposal_index=index
    )
    state.conversation_history.append(AssistantMessage.text(question))


def test_bound_confirmation_changes_only_three_descriptions(investigating, tools):
    state = investigating
    state.customer_details = state.customer_details.model_copy(
        update={"order_ids": ("#A", "#B")}
    )
    present_for_mask_test(state)
    state.conversation_history.append(UserMessage.text("Yes, please go ahead."))
    before = state.model_dump()
    with patch("retail_agent.context._CONFIRMATION_DESCRIPTIONS", {}):
        baseline = build_context(state, POLICY, tools, first_customer_decision=True)
    current = build_context(state, POLICY, tools, first_customer_decision=True)
    assert state.model_dump() == before and current.messages == baseline.messages
    assert current.stage == baseline.stage and current.feedback == baseline.feedback
    assert len(current.tools) == len(baseline.tools)
    changed = set()
    for old, new in zip(baseline.tools, current.tools, strict=True):
        old_description = old["function"]["description"]
        new_description = new["function"]["description"]
        assert old == {
            **new,
            "function": {**new["function"], "description": old_description},
        }
        if old_description != new_description:
            assert new_description.startswith(old_description + " ")
            changed.add(new["function"]["name"])
    assert changed == {"interpret_confirmation", "propose_action", "respond"}
    assert "set_order" not in names(current)
    assert {
        "set_intent",
        "identity_changed",
        "dispute_order_details",
        "withdraw_request",
    } <= names(current)
    with patch("retail_agent.context._CONFIRMATION_DESCRIPTIONS", {}):
        assert (
            build_context(state, POLICY, tools, first_customer_decision=True)
            == baseline
        )


@pytest.mark.parametrize(
    "situation",
    [
        "identification",
        "investigation",
        "initial_proposal",
        "awaiting_reply",
        "consumed_reply",
        "invalidated_reply",
        "superseded_reply",
    ],
)
def test_confirmation_descriptions_unchanged_without_bound_reply(
    investigating, tools, situation
):
    from retail_agent.llm import UpdateObjective
    from retail_agent.orchestrator import apply_objective_change

    if situation == "identification":
        state = WorkflowState(
            status="active", conversation_history=[UserMessage.text(EMAIL)]
        )
    else:
        state = investigating
        if situation == "investigation":
            state.order_details = None
        elif situation != "initial_proposal":
            present_for_mask_test(state)
            if situation != "awaiting_reply":
                state.conversation_history.append(UserMessage.text("Yes"))
                if situation == "consumed_reply":
                    state.confirmed_action = Confirmation(
                        action=CANCEL, proposal_index=2, reply_index=3
                    )
                elif situation == "invalidated_reply":
                    apply_objective_change(
                        state,
                        UpdateObjective(
                            decision_type="update_objective", change="correct_order"
                        ),
                    )
                elif situation == "superseded_reply":
                    state.conversation_history.append(
                        AssistantMessage.text("Could you clarify?")
                    )
                    state.conversation_history.append(UserMessage.text("Yes"))
    with patch("retail_agent.context._CONFIRMATION_DESCRIPTIONS", {}):
        baseline = build_context(state, POLICY, tools)
    assert build_context(state, POLICY, tools) == baseline
    assert "interpret_confirmation" not in names(baseline)


def test_confirmation_masks_redundant_choices_and_preserves_corrections(
    investigating, tools
):
    from retail_agent.llm import UpdateObjective
    from retail_agent.orchestrator import apply_objective_change

    state = investigating
    original = schemas(state, tools)
    assert "interpret_confirmation" not in original
    assert original["respond"]["properties"]["kind"]["enum"] == [
        "acknowledge",
        "clarify",
    ]
    assert original["request_information"]["properties"]["field"]["enum"] == ["reason"]
    present_for_mask_test(state)
    waiting = schemas(state, tools)
    assert (
        not {"propose_action", "interpret_confirmation", "request_information"}
        & waiting.keys()
    )

    state.conversation_history.append(UserMessage.text("Actually, I made a mistake."))
    current = schemas(state, tools, first_customer_decision=True)
    assert current["respond"]["properties"]["kind"]["enum"] == ["clarify"]
    assert (
        "withdrawn"
        in current["interpret_confirmation"]["properties"]["interpretation"]["enum"]
    )
    assert {
        "interpret_confirmation",
        "withdraw_request",
        "set_intent",
        "dispute_order_details",
        "identity_changed",
        "respond",
        "suggest_escalation",
    } <= current.keys()
    assert (
        not {"get_order_details", "get_user_details", "request_information"}
        & current.keys()
    )
    validator = Draft202012Validator(current["propose_action"])
    assert not validator.is_valid({"action": CANCEL.model_dump()})
    revised = CANCEL.model_copy(update={"reason": "ordered by mistake"})
    validator.validate({"action": revised.model_dump()})
    for change in ("dispute_order_details", "withdraw_request"):
        Draft202012Validator(current[change]).validate({})
    apply_objective_change(
        state, UpdateObjective(decision_type="update_objective", change="correct_order")
    )
    after_correction = schemas(state, tools)
    assert "get_order_details" in after_correction
    assert "interpret_confirmation" not in after_correction
    assert after_correction["respond"] == original["respond"]


def test_dynamic_schemas_isolate_sessions_and_preserve_authentication_recovery(
    identifying, tools
):
    email = identifying
    missing = WorkflowState(status="active")
    assert "request_information" not in schemas(email, tools)
    missing_schema = schemas(missing, tools)
    assert missing_schema["request_information"]["properties"]["field"]["enum"] == [
        "identity"
    ]
    email.last_error = WorkflowError(code="read_failed", message="Lookup failed")
    assert {LOOKUP, "request_information"} <= schemas(email, tools).keys()
    email.last_error = None
    assert "request_information" not in schemas(email, tools)
    assert schemas(missing, tools) == missing_schema


@pytest.mark.parametrize("kind", ["proposal", "read", "information", "restriction"])
def test_deterministic_gates_block_masked_requests_even_after_parser(
    investigating, tools, kind
):
    from retail_agent.orchestrator import handle_message
    from retail_agent.state import InferenceRecord

    state = investigating
    present_for_mask_test(state)
    payloads = {
        "proposal": {"decision_type": "propose_action", "action": CANCEL.model_dump()},
        "read": {
            "decision_type": "request_tool",
            "call": {"name": "get_order_details", "order_id": "#A"},
        },
        "information": {"decision_type": "request_information", "field": "reason"},
        "restriction": {"decision_type": "respond", "kind": "order_not_pending"},
    }
    decision = parse_decision(state.stage, payloads[kind])
    record = InferenceRecord(stage="investigate", model="offline", latency_seconds=0)
    with patch(
        "retail_agent.orchestrator.infer", return_value=(decision, record)
    ) as model:
        reply, _ = handle_message(
            UserMessage.text("Yes."), state, policy=POLICY, tools=tools
        )
    assert model.call_count == 2 and state.last_error.code == "invalid_decision"
    assert (
        not reply.tool_calls
        and not state.tool_call_history
        and not state.validation_history
    )


def test_empty_function_set_stops_without_inference(identifying, tools):
    from retail_agent.llm import ModelInput
    from retail_agent.orchestrator import handle_message

    with (
        patch(
            "retail_agent.orchestrator.build_context",
            return_value=ModelInput("identify", [], []),
        ),
        patch("retail_agent.orchestrator.infer") as model,
    ):
        reply, state = handle_message(
            UserMessage.text(EMAIL), identifying, policy=POLICY, tools=tools
        )
    model.assert_not_called()
    assert (
        reply.content and not reply.tool_calls and state.termination_reason == "failed"
    )


def test_withdrawal_remains_available_during_confirmation(investigating, tools):
    from retail_agent.orchestrator import handle_message

    present_for_mask_test(investigating)
    withdrawal = function_call("withdraw_request")
    with patch(
        "retail_agent.llm.litellm.completion",
        return_value=response(calls=[withdrawal]),
    ) as model:
        reply, state = handle_message(
            UserMessage.text("Please stop."), investigating, policy=POLICY, tools=tools
        )
    model.assert_called_once()
    assert state.termination_reason == "cancelled" and state.presentation is None
    assert not reply.tool_calls and not state.validation_history


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("set_order", {"intent": "cancel", "order_id": "#B"}),
        ("set_intent", {"intent": "cancel", "order_id": "#A"}),
        ("set_intent", {"intent": None}),
        ("set_order", {"order_id": None}),
        ("set_order", {"change": "set_order", "order_id": "#B"}),
        ("withdraw_request", {"intent": None, "order_id": None}),
        ("identity_changed", {"email": EMAIL}),
        ("dispute_order_details", {"order_id": "#A"}),
    ],
)
def test_objective_schemas_reject_incompatible_arguments(
    investigating, tools, name, args
):
    investigating.customer_details = investigating.customer_details.model_copy(
        update={"order_ids": ("#A", "#B")}
    )
    investigating.conversation_history.append(UserMessage.text("Cancel #B."))
    context = build_context(investigating, POLICY, tools, first_customer_decision=True)
    schema = next(
        t["function"]["parameters"]
        for t in context.tools
        if t["function"]["name"] == name
    )
    assert not Draft202012Validator(schema).is_valid(args)
    with pytest.raises(ValueError):
        parse_response(context, response(calls=[function_call(name, **args)]))


def test_objective_mask_preserves_alternatives_and_withdrawal(investigating, tools):
    state = investigating
    assert "set_order" not in schemas(state, tools)
    state.customer_details = state.customer_details.model_copy(
        update={"order_ids": ("#A", "#B")}
    )
    present_for_mask_test(state)
    state.conversation_history.append(UserMessage.text("Actually, use #B."))
    current = schemas(state, tools, first_customer_decision=True)
    assert current["set_order"]["properties"]["order_id"]["enum"] == ["#B"]
    assert current["set_intent"]["properties"]["intent"]["enum"] == ["unsupported"]
    assert {
        "interpret_confirmation",
        "withdraw_request",
        "identity_changed",
        "dispute_order_details",
    } <= current.keys()
    assert current["withdraw_request"]["properties"] == {}
    assert "update_objective" not in current


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("set_order", {"order_id": "#A"}, "objective_already_recorded"),
        ("set_order", {"order_id": "#FOREIGN"}, "unauthorized_order_reference"),
    ],
)
def test_objective_updates_rechecked_after_provider_parse(
    investigating, tools, name, args, error
):
    from retail_agent.orchestrator import handle_message

    state = investigating
    state.customer_details = state.customer_details.model_copy(
        update={"order_ids": ("#A", "#B")}
    )
    with patch(
        "retail_agent.llm.litellm.completion",
        side_effect=[
            response(calls=[function_call(name, **args)]),
            response(calls=[ACK]),
        ],
    ):
        reply, state = handle_message(
            UserMessage.text("Keep #A and cancel #B."),
            state,
            policy=POLICY,
            tools=tools,
        )
    assert (
        state.inferences[0].rejection == error
        and state.target_order_id == "#A"
        and state.intent == "cancel"
    )
    assert not reply.tool_calls and not state.validation_history


def test_rejecting_proposal_leaves_objective_open(investigating, tools):
    from retail_agent.orchestrator import handle_message

    present_for_mask_test(investigating)
    rejection = function_call(
        "interpret_confirmation",
        interpretation="rejected",
        proposal_index=2,
        reply_index=3,
    )
    with patch(
        "retail_agent.llm.litellm.completion", return_value=response(calls=[rejection])
    ):
        reply, state = handle_message(
            UserMessage.text("No, keep the order."),
            investigating,
            policy=POLICY,
            tools=tools,
        )
    assert state.status == "active" and state.target_order_id == "#A"
    assert state.confirmed_action is None and not reply.tool_calls


@pytest.mark.parametrize(
    ("handling", "intent", "fresh", "function", "values"),
    [
        ("intent-legacy", None, False, "set_intent", ["cancel", "unsupported"]),
        ("intent-legacy", "cancel", True, "set_intent", ["unsupported"]),
        ("intent-split", None, False, "set_intent", ["cancel", "unsupported"]),
        ("intent-split", "cancel", True, "change_intent", ["unsupported"]),
        ("intent-split", "unsupported", True, "change_intent", ["cancel"]),
        ("intent-split", "cancel", False, None, []),
        ("intent-split", "unsupported", False, None, []),
    ],
)
def test_intent_handling_menu(
    investigating, tools, handling, intent, fresh, function, values
):
    investigating.intent = intent
    context = build_context(
        investigating,
        POLICY,
        tools,
        intent_handling=handling,
        first_customer_decision=fresh,
    )
    offered = {t["function"]["name"]: t for t in context.tools}
    candidates = {"set_intent", "change_intent"}
    assert candidates & offered.keys() == ({function} if function else set())
    if function is None:
        return
    definition = offered[function]
    check_strict(definition)
    schema = definition["function"]["parameters"]["properties"]["intent"]
    assert schema["enum"] == values
    if function == "change_intent":
        assert schema["description"] == (
            "The customer's new objective. Select `unsupported` when the customer "
            "switches to a request outside the supported workflow."
        )
    elif handling == "intent-split":
        assert definition["function"]["description"].startswith(
            "Establish the customer's initial objective."
        )
    else:
        assert definition["function"]["description"].startswith("Establish or replace")
    normalized = parse_response(
        context, response(calls=[function_call(function, intent=values[0])])
    )
    assert normalized.change == "set_intent" and normalized.intent == values[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Cancel my order.", []),
        ("Cancel #PRIVATE.", []),
        ("Cancel 00123.", ["#00123"]),
        ("Cancel #00123.", ["#00123"]),
        ("Cancel #00123 or #B, not #PRIVATE.", ["#B", "#00123"]),
    ],
)
def test_order_mask_retains_customer_evidence_through_authentication(
    identifying, tools, text, expected
):
    state = identifying
    state.conversation_history.insert(0, UserMessage.text(text))
    before = schemas(state, tools)
    assert ("set_order" in before) == (text != "Cancel my order.")
    assert "dispute_order_details" not in before
    state.stage = "investigate"
    state.intent = "cancel"
    state.identity = IdentityEvidence(call_id="lookup", customer_id="user")
    state.customer_details = CustomerDetails(
        call_id="profile", customer_id="user", order_ids=("#B", "#123", "#00123")
    )
    current = schemas(state, tools)
    assert "order_id" in current["request_information"]["properties"]["field"]["enum"]
    assert "dispute_order_details" not in current
    if expected:
        assert current["set_order"]["properties"]["order_id"]["enum"] == expected
    else:
        assert "set_order" not in current


def test_order_masks_after_retrieval_and_invalidation(investigating, tools):
    state = investigating
    state.conversation_history.append(
        UserMessage.text("The contents of #A look wrong.")
    )
    assert "dispute_order_details" not in schemas(state, tools)
    fresh = schemas(state, tools, first_customer_decision=True)
    assert "dispute_order_details" in fresh and "set_order" not in fresh
    assert "correct_order" not in fresh
    state.order_details = None
    for first in (False, True):
        current = schemas(state, tools, first_customer_decision=first)
        assert "dispute_order_details" not in current
        assert "get_order_details" in current
