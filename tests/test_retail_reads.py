"""Checkpoint 3. Only the pinned τ-bench runner dispatches calls."""

import json
from unittest.mock import patch

import pytest
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import TerminationReason
from tau2.data_model.tasks import Task, UserScenario
from tau2.domains.retail.environment import get_environment
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator_base import STOP, HalfDuplexUser, UserState

from retail_agent.agent import RetailAgent
from retail_agent.llm import Respond, UpdateObjective
from retail_agent.orchestrator import (
    apply_objective_change,
    emit_read,
    handle_message,
    receive_message,
)
from retail_agent.state import (
    CancellationAction,
    CustomerDetails,
    EmailLookup,
    ExecutionResult,
    IdentityEvidence,
    InferenceRecord,
    ItemLookup,
    NameZipLookup,
    OrderDetails,
    OrderLookup,
    PendingToolCall,
    ProductLookup,
    Transfer,
    UserLookup,
    ValidationResult,
    WorkflowState,
)
from retail_agent.tools import get_permitted_tools

EMAIL = EmailLookup(name="find_user_id_by_email", email="alex@example.org")
NAME_ZIP = NameZipLookup(
    name="find_user_id_by_name_zip", first_name="Alex", last_name="Lee", zip="01234"
)
USER = UserLookup(name="get_user_details", user_id="alex_lee_123")
ORDER = OrderLookup(name="get_order_details", order_id="#A")
PRODUCT = ProductLookup(name="get_product_details", product_id="prod")
ITEM = ItemLookup(name="get_item_details", item_id="item")
CANCEL = CancellationAction(
    name="cancel_pending_order", order_id="#A", reason="ordered by mistake"
)
WRITE = PendingToolCall(call_id="write", call=CANCEL)


@pytest.fixture(scope="module")
def env():
    return get_environment()


@pytest.fixture
def tools(env):
    return env.get_tools()


@pytest.fixture
def identifying():
    return WorkflowState(
        status="active",
        conversation_history=[
            UserMessage.text("I'm Alex Lee. Email is Alex@example.org."),
            UserMessage.text("ZIP is 01234."),
        ],
    )


@pytest.fixture
def investigating():
    return WorkflowState(
        status="active",
        stage="investigate",
        intent="cancel",
        target_order_id="#A",
        identity=IdentityEvidence(call_id="identity", customer_id=USER.user_id),
        customer_details=CustomerDetails(
            call_id="profile", customer_id=USER.user_id, order_ids=("#A", "#B")
        ),
        order_details=OrderDetails(
            call_id="order",
            user_id=USER.user_id,
            order_id="#A",
            item_ids=("item",),
            product_ids=("prod",),
            status="pending",
            payment_history=(),
        ),
    )


def names(state, caller, tools):
    return {
        schema["function"]["name"]
        for schema in get_permitted_tools(state, caller, tools)
    }


def change(state, event, **kwargs):
    apply_objective_change(
        state, UpdateObjective(decision_type="update_objective", change=event, **kwargs)
    )


def result(state, content, **kwargs):
    return ToolMessage(
        role="tool", id=state.pending_tool_call.call_id, content=content, **kwargs
    )


def test_schema_exposure_and_emission_check_stage_and_caller(
    identifying, investigating, tools
):
    for state, stage, allowed, calls, other_names in [
        (identifying, "identify", "llm", [EMAIL, NAME_ZIP], set()),
        (
            investigating,
            "investigate",
            "llm",
            [PRODUCT, ITEM],
            {USER.name, ORDER.name},
        ),
        (
            investigating,
            "investigate",
            "python",
            [USER, ORDER],
            {PRODUCT.name, ITEM.name},
        ),
        (investigating, "validate", "python", [USER, ORDER, PRODUCT, ITEM], set()),
    ]:
        state.stage = stage
        denied = "python" if allowed == "llm" else "llm"
        assert names(state, allowed, tools) == {call.name for call in calls}
        assert names(state, denied, tools) == other_names
        for call in calls:
            if call.name not in other_names:
                with pytest.raises(ValueError):
                    emit_read(state, call, denied, tools)
            message, _ = emit_read(state.model_copy(deep=True), call, allowed, tools)
            assert message.tool_calls[0].name == call.name


def test_verify_stage_only_for_affected_uncertain_order(investigating, tools):
    state = investigating
    state.stage = "execute_and_verify"
    assert not names(state, "python", tools)
    state.execution_result = ExecutionResult(emitted=WRITE, outcome="uncertain")
    assert not names(state, "python", tools)
    state.execution_result = ExecutionResult(
        emitted=WRITE.model_copy(update={"before": state.order_details}),
        outcome="uncertain",
    )
    assert state.order_verified
    assert not names(state, "llm", tools)
    assert names(state, "python", tools) == {ORDER.name}
    with pytest.raises(ValueError):
        emit_read(state, ORDER.model_copy(update={"order_id": "#B"}), "python", tools)
    emit_read(state, ORDER, "python", tools)


@pytest.mark.parametrize(
    ("intent", "target"),
    [("cancel", None), ("unsupported", "#A"), ("cancel", "#foreign")],
)
def test_python_order_read_in_investigation_requires_selected_cancellation(
    investigating, tools, intent, target
):
    investigating.intent = intent
    investigating.target_order_id = target
    assert ORDER.name not in names(investigating, "python", tools)
    with pytest.raises(ValueError):
        emit_read(investigating, ORDER, "python", tools)
    assert investigating.pending_tool_call is None


@pytest.mark.parametrize(
    "call", [CANCEL, Transfer(name="transfer_to_human_agents", summary="Help")]
)
@pytest.mark.parametrize("caller", ["llm", "python"])
def test_no_write_or_transfer_through_read_interface(
    investigating, tools, caller, call
):
    investigating.stage = "execute_and_verify"
    with pytest.raises(ValueError):
        emit_read(investigating, call, caller, tools)
    assert investigating.pending_tool_call is None


@pytest.mark.parametrize(
    "condition",
    ["initialized", "terminated", "budget", "missing_tool", "authenticated"],
)
def test_emission_rechecks_current_state(identifying, tools, condition):
    assert EMAIL.name in names(identifying, "llm", tools)
    if condition == "budget":
        identifying.step_count = identifying.step_limit
    elif condition == "authenticated":
        identifying.identity = IdentityEvidence(
            call_id="previous", customer_id=USER.user_id
        )
    elif condition == "missing_tool":
        tools = []
    else:
        identifying.status = condition
    assert not names(identifying, "llm", tools)
    with pytest.raises(ValueError):
        emit_read(identifying, EMAIL, "llm", tools)
    assert not identifying.tool_call_history


@pytest.mark.parametrize(
    ("text", "call"),
    [
        ("notalex@example.org", EMAIL),
        ("alex@example.org.invalid", EMAIL),
        ("alex@@example.org", EMAIL.model_copy(update={"email": "alex@@example.org"})),
        ("alex@example", EMAIL.model_copy(update={"email": "alex@example"})),
        ("Alex Lee 012345", NAME_ZIP),
        ("Alex Leeway 01234", NAME_ZIP),
        ("Alex Lee 1234", NAME_ZIP),
        ("Alex 01234", NAME_ZIP),
    ],
)
def test_identifiers_must_be_complete_customer_input(identifying, tools, text, call):
    identifying.conversation_history = [
        AssistantMessage.text("Alex Lee 01234 alex@example.org"),
        UserMessage.text(text),
    ]
    with pytest.raises(ValueError):
        emit_read(identifying, call, "llm", tools)


@pytest.mark.parametrize(
    "call",
    [
        USER.model_copy(update={"user_id": "other"}),
        ORDER.model_copy(update={"order_id": "#B"}),
        ORDER.model_copy(update={"order_id": "#foreign"}),
        PRODUCT.model_copy(update={"product_id": "item"}),
        ITEM.model_copy(update={"item_id": "prod"}),
    ],
)
def test_reads_require_matching_business_evidence(investigating, tools, call):
    with pytest.raises(ValueError):
        emit_read(
            investigating,
            call,
            "python" if isinstance(call, UserLookup) else "llm",
            tools,
        )
    assert not investigating.tool_call_history


def test_no_customer_record_access_without_matching_profile(investigating, tools):
    state = investigating
    state.customer_details = state.customer_details.model_copy(
        update={"customer_id": "stranger"}
    )
    assert not names(state, "llm", tools)
    assert names(state, "python", tools) == {USER.name}
    state.customer_details = None
    with pytest.raises(ValueError):
        emit_read(state, ORDER, "llm", tools)
    state.identity = None
    assert not names(state, "llm", tools)


def test_installed_parameters_checked_before_emission(identifying, tools):
    # Deliberately bypass the normal typed decision boundary.
    broken = EMAIL.model_copy(update={"email": 123})
    with pytest.raises(ValueError, match="valid string"):
        emit_read(identifying, broken, "llm", tools)
    assert identifying.pending_tool_call is None


def test_one_call_exact_arguments_unique_id_private_copy(identifying, tools):
    message, state = emit_read(identifying, NAME_ZIP, "llm", tools)
    assert message.content is None and len(message.tool_calls) == 1
    request = message.tool_calls[0]
    assert request.id == state.pending_tool_call.call_id
    assert request.requestor == "assistant"
    assert request.arguments == {
        "first_name": "Alex",
        "last_name": "Lee",
        "zip": "01234",
    }
    assert state.step_count == 1 and state.tool_call_history == [message]
    request.arguments["zip"] = "bad"
    assert state.tool_call_history[0].tool_calls[0].arguments["zip"] == "01234"
    assert state.pending_tool_call.call == NAME_ZIP
    assert not names(state, "llm", tools)
    with pytest.raises(ValueError):
        emit_read(state, EMAIL, "llm", tools)
    handle_message(result(state, "Error: User not found", error=True), state)
    new, _ = emit_read(state, EMAIL, "llm", tools)
    assert new.tool_calls[0].id != request.id


@pytest.mark.parametrize("kind", ["wrong_id", "wrong_requestor", "batch"])
def test_unmatched_results_leave_call_pending_then_accept_only_once(
    identifying, tools, kind
):
    _, state = emit_read(identifying, EMAIL, "llm", tools)
    pending = state.pending_tool_call
    valid = result(state, USER.user_id)
    foreign = result(state, "foreign_user_100")
    if kind == "wrong_id":
        foreign.id = "other"
    elif kind == "wrong_requestor":
        foreign.requestor = "user"
    else:
        foreign = MultiToolMessage(role="tool", tool_messages=[foreign, valid])
    handle_message(foreign, state)
    assert state.pending_tool_call == pending and not state.authenticated
    assert state.last_error.code == "unmatched_result"
    handle_message(valid, state)
    assert state.pending_tool_call is None and state.last_error is None
    assert state.identity == IdentityEvidence(
        call_id=pending.call_id, customer_id=USER.user_id
    )
    assert state.stage == "investigate"
    emit_read(state, USER, "python", tools)
    current = state.pending_tool_call
    handle_message(valid, state)
    assert (
        state.last_error.code == "unmatched_result"
        and state.pending_tool_call == current
    )
    assert state.customer_details is None


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("Error: PRIVATE", True),
        ("Error: PRIVATE", False),
        (None, False),
        ('{"user_id":"alex_lee_123"}', False),
        ("", False),
        (USER.user_id, True),
    ],
)
def test_bad_lookup_never_authenticates_or_echoes_content(
    identifying, tools, content, error
):
    _, state = emit_read(identifying, EMAIL, "llm", tools)
    reply, _ = handle_message(result(state, content, error=error), state)
    assert not state.authenticated and state.pending_tool_call is None
    assert state.last_error.code == ("read_failed" if error else "invalid_result")
    assert "PRIVATE" not in reply.content + state.last_error.message
    assert state.tool_call_history[-1].content == content


def test_identity_correction_retires_pending_lookup_and_old_identifiers(
    identifying, tools
):
    _, state = emit_read(identifying, EMAIL, "llm", tools)
    old = result(state, USER.user_id)
    state.conversation_history.append(UserMessage.text("Actually use new@example.org."))
    change(state, "identity_changed")
    handle_message(old, state)
    assert not state.authenticated and state.last_error.code == "stale_result"
    assert names(state, "llm", tools) == {EMAIL.name}
    with pytest.raises(ValueError):
        emit_read(state, EMAIL, "llm", tools)


def test_changing_order_back_does_not_revive_stale_request(investigating, tools):
    investigating.order_details = None
    _, state = emit_read(investigating, ORDER, "llm", tools)
    change(state, "set_order", order_id="#B")
    change(state, "set_order", order_id="#A")
    handle_message(result(state, "stale"), state)
    assert state.pending_tool_call is None and state.order_details is None
    assert state.last_error.code == "stale_result"


@pytest.mark.parametrize("write", [False, True])
def test_late_result_after_withdrawal_records_once_without_reopening(
    identifying, tools, write
):
    state = identifying
    if write:
        state.pending_tool_call = WRITE
    else:
        emit_read(state, EMAIL, "llm", tools)
    change(state, "withdraw_request")
    late = result(state, "cancelled" if write else USER.user_id)
    reply, _ = handle_message(late, state)
    assert reply.tool_calls is None and state.pending_tool_call is None
    assert state.status == "terminated" and state.termination_reason == "cancelled"
    assert not state.authenticated and state.tool_call_history[-1] == late
    if write:
        assert state.execution_result == ExecutionResult(
            emitted=WRITE, outcome="uncertain"
        )
    before = state.model_dump()
    handle_message(late, state)
    assert state.model_dump() == before


@pytest.mark.parametrize(
    ("call", "overrides"),
    [
        (ORDER, {"user_id": "PRIVATE"}),
        (ORDER, {"order_id": "#PRIVATE"}),
        (ORDER, {"status": "PRIVATE"}),
        (USER, {"user_id": "PRIVATE"}),
        (PRODUCT, {"product_id": "PRIVATE"}),
        (ITEM, {"item_id": "PRIVATE"}),
    ],
)
def test_mismatched_records_stay_private(investigating, tools, env, call, overrides):
    db = env.tools.db
    product = next(iter(db.products.values()))
    source = {
        ORDER: next(iter(db.orders.values())),
        USER: next(iter(db.users.values())),
        PRODUCT: product,
        ITEM: next(iter(product.variants.values())),
    }[call]
    data = source.model_dump() | {"user_id": USER.user_id, "order_id": "#A"} | overrides
    if call == ORDER:
        investigating.order_details = None
    _, state = emit_read(
        investigating, call, "python" if call == USER else "llm", tools
    )
    reply, _ = handle_message(result(state, json.dumps(data)), state)
    assert state.last_error.code == "invalid_result" and state.pending_tool_call is None
    assert "PRIVATE" in state.tool_call_history[-1].content
    assert "PRIVATE" not in state.model_dump_json(exclude={"tool_call_history"})
    assert reply.tool_calls is None
    if call in [USER, ORDER]:
        assert not state.order_verified


def test_changed_order_revokes_validation(investigating, tools, env):
    source = next(iter(env.tools.db.orders.values()))
    state = investigating
    state.stage = "validate"
    state.proposed_action = CANCEL
    state.validation_result = ValidationResult(action=CANCEL, errors=())
    emit_read(state, ORDER, "python", tools)
    data = source.model_dump() | {
        "order_id": "#A",
        "user_id": USER.user_id,
        "status": "delivered",
    }
    handle_message(result(state, json.dumps(data)), state)
    assert state.order_details.status == "delivered" and state.order_verified
    assert state.stage == "investigate" and state.validation_result is None
    assert state.proposed_action is None


@pytest.mark.parametrize("by_email", [True, False])
def test_offline_retail_round_trip(env, tools, by_email):
    """Script the decisions offline. τ-bench validates the conversation and runs the reads."""
    before = env.get_db_hash()
    user = next(u for u in env.tools.db.users.values() if u.orders)
    if by_email:
        text = user.email
        lookup = EmailLookup(name=EMAIL.name, email=user.email)
    else:
        text = f"{user.name.first_name} {user.name.last_name}, {user.address.zip}"
        lookup = NameZipLookup(
            name=NAME_ZIP.name, **user.name.model_dump(), zip=user.address.zip
        )

    class Customer(HalfDuplexUser[UserState]):
        def get_init_state(self, message_history=None):
            return UserState(system_messages=[], messages=message_history or [])

        def generate_next_message(self, message, state):
            reply = UserMessage.text(STOP if state.messages else text, cost=0.0)
            state.messages.extend([message, reply])
            return reply, state

    class ScriptedReads(RetailAgent):
        def generate_next_message(self, message, state):
            if (
                state.pending_tool_call
                and state.pending_tool_call.call.name == ITEM.name
            ):
                with patch(
                    "retail_agent.orchestrator.infer",
                    return_value=(
                        Respond(
                            decision_type="respond",
                            kind="acknowledge",
                        ),
                        InferenceRecord(
                            stage="investigate",
                            model="offline",
                            latency_seconds=0.0,
                            cost_usd=0.0,
                        ),
                    ),
                ):
                    return super().generate_next_message(message, state)
            receive_message(message, state)
            assert state.last_error is None
            if not state.authenticated:
                call = lookup
            elif not state.customer_details:
                assert names(state, "python", self.tools) == {USER.name}
                call = UserLookup(name=USER.name, user_id=state.customer_id)
            elif not state.order_details:
                target = state.customer_details.order_ids[0]
                change(state, "set_order", order_id=target)
                call = OrderLookup(name=ORDER.name, order_id=target)
            elif not state.product_details:
                call = ProductLookup(
                    name=PRODUCT.name, product_id=state.order_details.product_ids[0]
                )
            else:
                call = ItemLookup(
                    name=ITEM.name, item_id=state.order_details.item_ids[0]
                )
            return emit_read(
                state,
                call,
                "python" if isinstance(call, UserLookup) else "llm",
                self.tools,
            )

    runner = Orchestrator(
        domain="retail",
        agent=ScriptedReads(tools=tools, domain_policy=env.get_policy()),
        user=Customer(),
        environment=env,
        max_steps=20,
        validate_communication=True,
        task=Task(
            id="offline-read",
            user_scenario=UserScenario(instructions="Offline read check"),
        ),
    )
    with (
        patch("tau2.utils.llm_utils.completion", side_effect=AssertionError) as model,
        patch.object(env, "get_response", wraps=env.get_response) as dispatch,
    ):
        simulation = runner.run()
    model.assert_not_called()
    assert dispatch.call_count == 5
    assert simulation.termination_reason == TerminationReason.USER_STOP
    state = runner.agent_state
    assert state.customer_id == user.user_id and state.order_verified
    assert state.pending_tool_call is None and state.last_error is None
    assert len(state.conversation_history) == 3
    assert len(state.tool_call_history) == 10
    facts = [
        state.identity,
        state.customer_details,
        state.order_details,
        state.product_details,
        state.item_details,
    ]
    assert len({fact.call_id for fact in facts}) == 5
    for index, fact in enumerate(facts):
        message, observation = state.tool_call_history[2 * index : 2 * index + 2]
        (request,) = message.tool_calls
        assert message.content is None and not observation.error
        assert request.id == observation.id == fact.call_id
    assert env.get_db_hash() == before
    change(state, "identity_changed")
    assert state.item_details is state.product_details is state.order_details is None


def test_zip_alone_cannot_supply_names(identifying, tools):
    identifying.conversation_history = [UserMessage.text("01234")]
    assert not names(identifying, "llm", tools)
    with pytest.raises(ValueError):
        emit_read(identifying, NAME_ZIP, "llm", tools)


def test_profile_refresh_revokes_order_access(investigating, tools, env):
    state = investigating
    state.proposed_action = CANCEL
    profile = next(iter(env.tools.db.users.values())).model_dump()
    profile.update(user_id=USER.user_id, orders=[])
    emit_read(state, USER, "python", tools)
    handle_message(result(state, json.dumps(profile)), state)
    assert state.last_error is None and state.customer_details.order_ids == ()
    assert state.order_details is None and state.proposed_action is None
    assert not names(state, "llm", tools)


def test_result_is_processed_at_budget_limit_but_no_new_call(identifying, tools):
    identifying.step_limit = 1
    _, state = emit_read(identifying, EMAIL, "llm", tools)
    receive_message(result(state, USER.user_id), state)
    assert state.authenticated and state.pending_tool_call is None
    with pytest.raises(ValueError):
        emit_read(state, USER, "python", tools)


def test_order_retrieval_returns_after_same_order_evidence_is_invalidated(
    investigating, tools
):
    state = investigating
    assert ORDER.name not in names(state, "llm", tools)
    change(state, "correct_order")
    assert state.target_order_id == ORDER.order_id and state.order_details is None
    assert ORDER.name in names(state, "llm", tools)
    reply, _ = emit_read(state, ORDER, "llm", tools)
    assert reply.tool_calls[0].arguments == {"order_id": ORDER.order_id}


def test_order_without_a_target_excludes_only_the_verified_order(investigating, tools):
    state = investigating
    state.target_order_id = None
    schemas = {
        s["function"]["name"]: s["function"]["parameters"]
        for s in get_permitted_tools(state, "llm", tools)
    }
    assert schemas[ORDER.name]["properties"]["order_id"]["enum"] == ["#B"]
    before = state.model_dump()
    with pytest.raises(ValueError, match="redundant"):
        emit_read(state, ORDER, "llm", tools)
    assert state.model_dump() == before
    with pytest.raises(ValueError):
        emit_read(
            state, ORDER.model_copy(update={"order_id": "#unowned"}), "llm", tools
        )
    reply, _ = emit_read(
        state, ORDER.model_copy(update={"order_id": "#B"}), "llm", tools
    )
    assert reply.tool_calls[0].arguments == {"order_id": "#B"}


def test_synthetic_redundant_read_leaves_verified_evidence_intact(
    investigating, tools, env
):
    from retail_agent.llm import RequestTool

    state = investigating
    before = (state.order_details, state.customer_details, state.target_order_id)
    redundant = RequestTool(decision_type="request_tool", call=ORDER)
    clarification = Respond(decision_type="respond", kind="clarify")
    record = InferenceRecord(stage="investigate", model="synthetic", latency_seconds=0)
    with patch(
        "retail_agent.orchestrator.infer",
        side_effect=[(redundant, record), (clarification, record)],
    ) as infer:
        reply, _ = handle_message(
            UserMessage.text("I still want to cancel this order."),
            state,
            tools=tools,
            policy=env.get_policy(),
        )
    assert all(
        ORDER.name not in {t["function"]["name"] for t in call.args[0].tools}
        for call in infer.call_args_list
    )
    assert not reply.tool_calls
    assert state.inferences[0].rejection == "request_tool_unavailable"
    assert (
        state.order_verified
        and not state.pending_tool_call
        and not state.tool_call_history
    )
    assert (
        state.order_details,
        state.customer_details,
        state.target_order_id,
    ) == before
