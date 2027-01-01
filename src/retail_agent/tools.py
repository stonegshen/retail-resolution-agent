"""Retail tool permissions, τ-bench message formatting and private result parsing."""

import re
from copy import deepcopy
from typing import Literal
from uuid import uuid4

from tau2.data_model.message import AssistantMessage, ToolCall
from tau2.domains.retail.data_model import Order, Product, User, Variant
from tau2.environment.tool import Tool

from .state import (
    CancellationAction,
    CustomerDetails,
    EmailLookup,
    IdentityEvidence,
    ItemDetails,
    ItemLookup,
    NameZipLookup,
    OrderDetails,
    OrderLookup,
    Payment,
    PendingToolCall,
    ProductDetails,
    ProductLookup,
    ReadCall,
    Stage,
    UserLookup,
    WorkflowState,
)
from .validation import (
    has_read_evidence,
    model_order_read_targets,
    model_read_relevant,
    validate_cancellation,
    validate_read_arguments,
)

Caller = Literal["llm", "python"]
Observation = (
    IdentityEvidence | CustomerDetails | OrderDetails | ProductDetails | ItemDetails
)

# Only these reads may be advertised. Cancellation has a separate Python-only gate.
_IDENTIFY = {"identify": ("llm",)}
_INVESTIGATE = {"investigate": ("llm",), "validate": ("python",)}
READ_PERMISSIONS: dict[str, dict[Stage, tuple[Caller, ...]]] = {
    "find_user_id_by_email": _IDENTIFY,
    "find_user_id_by_name_zip": _IDENTIFY,
    "get_user_details": {"investigate": ("python",), "validate": ("python",)},
    "get_order_details": {
        "investigate": ("llm", "python"),
        "validate": ("python",),
        "execute_and_verify": ("python",),
    },
    "get_product_details": _INVESTIGATE,
    "get_item_details": _INVESTIGATE,
}


def _available(state: WorkflowState, caller: Caller, name: str) -> bool:
    return (
        state.status == "active"
        and state.step_count < state.step_limit
        and state.pending_tool_call is None
        and caller in ("llm", "python")
        and caller in READ_PERMISSIONS.get(name, {}).get(state.stage, ())
        and not (
            name == "get_order_details"
            and caller == "python"
            and state.stage == "investigate"
            and (state.intent != "cancel" or state.target_order_id is None)
        )
        and has_read_evidence(state, name)
        and (caller != "llm" or model_read_relevant(state, name))
    )


def get_permitted_tools(
    state: WorkflowState, caller: Caller, tools: list[Tool]
) -> list[dict]:
    """Return only native schemas, never the bound environment functions."""
    schemas = []
    for tool in tools:
        if not _available(state, caller, tool.name):
            continue
        schema = tool.openai_schema
        if caller == "llm" and tool.name == "get_order_details" and state.order_details:
            # Without a selected target, another authorized order can still need a read.
            schema = deepcopy(schema)
            schema["function"]["parameters"]["properties"]["order_id"]["enum"] = list(
                model_order_read_targets(state)
            )
        schemas.append(schema)
    return schemas


def prepare_read(
    state: WorkflowState, call: ReadCall, caller: Caller, tools: list[Tool]
) -> tuple[PendingToolCall, AssistantMessage]:
    """Recheck permissions and the installed parameter schema at emission."""
    if not isinstance(call, ReadCall) or not _available(state, caller, call.name):
        raise ValueError("Read is unavailable")
    if (
        caller == "llm"
        and isinstance(call, OrderLookup)
        and call.order_id not in model_order_read_targets(state)
    ):
        raise ValueError("Order read is redundant or outside authorized scope")
    prepared = _format_call(call, tools, read_caller=caller)
    validate_read_arguments(state, call)
    return prepared


def prepare_cancellation(
    state: WorkflowState, tools: list[Tool]
) -> tuple[PendingToolCall, AssistantMessage]:
    """Only a current Python validation can supply the arguments for a write."""
    result = state.validation_result
    if (
        not result
        or not result.valid
        or validate_cancellation(state, result.action, recheck=True) != result
    ):
        raise ValueError("Missing or stale cancellation validation")
    return _format_call(result.action, tools, before=result.before)


def _format_call(
    call: ReadCall | CancellationAction,
    tools: list[Tool],
    *,
    before: OrderDetails | None = None,
    read_caller: Caller | None = None,
) -> tuple[PendingToolCall, AssistantMessage]:
    tool = next((tool for tool in tools if tool.name == call.name), None)
    if tool is None:
        raise ValueError("Tool is absent from the environment")
    arguments = dict(call)
    del arguments["name"]
    tool.params.model_validate(arguments, strict=True, extra="forbid")
    pending = PendingToolCall(
        call_id=uuid4().hex, call=call, before=before, read_caller=read_caller
    )
    request = ToolCall(
        id=pending.call_id, name=call.name, arguments=arguments, requestor="assistant"
    )
    return pending, AssistantMessage(role="assistant", tool_calls=[request], cost=0.0)


def parse_read(
    state: WorkflowState, pending: PendingToolCall, content: str
) -> Observation:
    """Normalize a correlated successful read. Recheck access before promoting facts."""
    call = pending.call
    if not isinstance(call, ReadCall) or not has_read_evidence(state, call.name):
        raise ValueError("Missing read evidence")
    validate_read_arguments(state, call)
    source = pending.call_id
    match call:
        case EmailLookup() | NameZipLookup():
            # τ-bench returns a bare retail ID, unlike the JSON business records.
            if re.fullmatch(r"[a-zA-Z]+_[a-zA-Z]+_[0-9]+", content):
                return IdentityEvidence(call_id=source, customer_id=content)
        case UserLookup():
            user = User.model_validate_json(content, strict=True)
            if user.user_id == call.user_id:
                return CustomerDetails(
                    call_id=source,
                    customer_id=user.user_id,
                    order_ids=tuple(user.orders),
                )
        case OrderLookup():
            order = parse_order(source, content)
            if order.order_id == call.order_id and order.user_id == state.customer_id:
                return order
        case ProductLookup():
            product = Product.model_validate_json(content, strict=True)
            if product.product_id == call.product_id and all(
                key == variant.item_id for key, variant in product.variants.items()
            ):
                return ProductDetails(
                    call_id=source,
                    product_id=product.product_id,
                    name=product.name,
                    item_ids=tuple(product.variants),
                )
        case ItemLookup():
            item = Variant.model_validate_json(content, strict=True)
            if item.item_id == call.item_id:
                return ItemDetails(
                    call_id=source,
                    item_id=item.item_id,
                    available=item.available,
                    price=item.price,
                    options=tuple(item.options.items()),
                )
    raise ValueError("Unexpected retail result")


def parse_order(source: str, content: str) -> OrderDetails:
    """Parse both order reads and cancellation responses without granting access."""
    order = Order.model_validate_json(content, strict=True)
    return OrderDetails(
        call_id=source,
        order_id=order.order_id,
        user_id=order.user_id,
        status=order.status,
        cancel_reason=order.cancel_reason,
        item_ids=tuple(item.item_id for item in order.items),
        product_ids=tuple(item.product_id for item in order.items),
        payment_history=tuple(Payment(**p.model_dump()) for p in order.payment_history),
    )
