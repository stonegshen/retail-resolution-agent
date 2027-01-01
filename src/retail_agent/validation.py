"""Deterministic checks for decisions, read access and confirmation evidence."""

import re
from math import isfinite
from typing import Annotated, Literal, get_args

from pydantic import Field, TypeAdapter
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.domains.retail.data_model import CancelReason, OrderStatus

from .llm import (
    Decision,
    IdentifyDecision,
    InvestigateDecision,
    OutcomeResponse,
    RequestInformation,
    RequestTool,
    Respond,
)
from .state import (
    CancellationAction,
    Confirmation,
    CustomerDetails,
    EmailLookup,
    ExecutionResult,
    IdentityLookup,
    IntentHandling,
    ItemLookup,
    NameZipLookup,
    OrderDetails,
    OrderLookup,
    PendingToolCall,
    ProductLookup,
    ReadCall,
    Stage,
    UserLookup,
    ValidationResult,
    WorkflowError,
    WorkflowState,
)

# Validation is Python-only. The model can only communicate during execution.
_DECISIONS = {
    "identify": TypeAdapter(
        Annotated[IdentifyDecision, Field(discriminator="decision_type")]
    ),
    "investigate": TypeAdapter(
        Annotated[InvestigateDecision, Field(discriminator="decision_type")]
    ),
    "execute_and_verify": TypeAdapter(OutcomeResponse),
}


def parse_decision(stage: Stage, payload: object) -> Decision:
    """Parse one normalized decision. Tool permissions are checked separately."""
    if stage not in _DECISIONS:
        raise ValueError("Model decisions are unavailable in this stage")
    decision = _DECISIONS[stage].validate_python(payload)
    if isinstance(decision, RequestTool):
        lookup = isinstance(decision.call, IdentityLookup)
        if lookup != (stage == "identify"):
            raise ValueError("Read request is unavailable in this stage")
    return decision


def matches_presentation(state: WorkflowState, approval: Confirmation) -> bool:
    """Check the binding of an interpreted reply, without inferring its meaning."""
    presented = state.presentation
    history = state.conversation_history
    if (
        presented is None
        or presented.action != state.proposed_action
        or approval.action != presented.action
        or approval.action.order_id != state.target_order_id
        or approval.proposal_index != presented.proposal_index
        or approval.reply_index != approval.proposal_index + 1
        or approval.reply_index != len(history) - 1
    ):
        return False
    prompt, reply = history[approval.proposal_index], history[approval.reply_index]
    return (
        isinstance(prompt, AssistantMessage)
        and prompt.content == presented.question
        and not prompt.is_tool_call()
        and isinstance(reply, UserMessage)
        and reply.has_text_content()
        and not reply.is_tool_call()
    )


# Match whole identifiers in customer turns only. Keep leading zeros in ZIPs.
_EMAIL = re.compile(
    r"(?<![\w.+@%-])[\w%+-]+(?:\.[\w%+-]+)*@"
    r"(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}"
    r"(?![\w@+-]|\.\w)"
)
_ZIP = re.compile(r"(?<![\w-])[0-9]{5}(?![\w-])")


_NAME = re.compile(r"(?<![\w.@'-])[^\W\d_]+(?:['-][^\W\d_]+)*(?![\w@'-]|\.\w)")


def _customer_text(state: WorkflowState) -> str:
    return "\n".join(
        message.content
        for message in state.conversation_history[state.identity_history_start :]
        if isinstance(message, UserMessage) and isinstance(message.content, str)
    )


def _allowed_orders(
    state: WorkflowState, *, verification: bool = True
) -> tuple[str, ...]:
    profile = current_customer_profile(state)
    if not profile:
        return ()
    target = state.target_order_id
    if verification and state.stage == "execute_and_verify":
        result = state.execution_result
        if (
            not result
            or result.outcome != "uncertain"
            or not isinstance(result.emitted.call, CancellationAction)
            or result.emitted.call.order_id != target
            or not execution_in_scope(state, result.emitted.before)
        ):
            return ()
    if target is None:
        return profile.order_ids
    return (target,) if target in profile.order_ids else ()


def current_customer_profile(state: WorkflowState) -> CustomerDetails | None:
    profile = state.customer_details
    if profile and profile.customer_id == state.customer_id:
        return profile
    return None


def has_read_evidence(state: WorkflowState, name: str) -> bool:
    """State prerequisites for offering a read, independent of its arguments."""
    if name == "find_user_id_by_email":
        return not state.authenticated and bool(_EMAIL.search(_customer_text(state)))
    if name == "find_user_id_by_name_zip":
        text = _customer_text(state)
        return (
            not state.authenticated
            and bool(_ZIP.search(text))
            and len(_NAME.findall(text)) >= 2
        )
    if not state.authenticated:
        return False
    if name == "get_user_details":
        return True
    allowed = _allowed_orders(state)
    if name == "get_order_details":
        return bool(allowed)
    order = state.order_details
    if not order or order.user_id != state.customer_id or order.order_id not in allowed:
        return False
    if name == "get_product_details":
        return bool(order.product_ids)
    return name == "get_item_details" and bool(order.item_ids)


def validate_read_arguments(state: WorkflowState, call: ReadCall) -> None:
    """Bind an actual request to the evidence that made the read available."""
    match call:
        case EmailLookup():
            valid = call.email.lower() in _EMAIL.findall(_customer_text(state).lower())
        case NameZipLookup():
            text = _customer_text(state)
            words = _NAME.findall(text.lower())
            first, last = call.first_name.lower(), call.last_name.lower()
            valid = (
                call.zip in _ZIP.findall(text)
                and first in words
                and last in words
                and (first != last or words.count(first) >= 2)
            )
        case UserLookup():
            valid = call.user_id == state.customer_id
        case OrderLookup():
            valid = call.order_id in _allowed_orders(state)
        case ProductLookup():
            valid = (
                state.order_details
                and call.product_id in state.order_details.product_ids
            )
        case ItemLookup():
            valid = state.order_details and call.item_id in state.order_details.item_ids
        case _:
            valid = False
    if not valid:
        raise ValueError("Arguments are missing customer or authorized tool evidence")


def _owned_target(state: WorkflowState) -> OrderDetails | None:
    order = state.order_details
    if (
        not order
        or not state.order_verified
        or state.session_customer_id not in (None, state.customer_id)
        or order.order_id not in _allowed_orders(state, verification=False)
        or not re.fullmatch(r"#[a-zA-Z0-9]+", order.order_id)
        or order.status not in get_args(OrderStatus)
    ):
        return None
    return order


def cancellation_order(state: WorkflowState) -> OrderDetails | None:
    """Only current, scoped, verified evidence can supply a customer-facing fact."""
    if (
        state.status != "active"
        or state.stage != "investigate"
        or state.intent != "cancel"
        or state.pending_tool_call
    ):
        return None
    return _owned_target(state)


def check_investigation_order(state: WorkflowState, action: CancellationAction) -> None:
    """Screen a proposal before presentation. Final write validation is separate."""
    order = cancellation_order(state)
    if not order or action.order_id != order.order_id or order.status != "pending":
        raise ValueError("Requires an owned pending order and cancellation intent")


def confirmation_reply(state: WorkflowState) -> Confirmation | None:
    """Find the current reply to an owned pending proposal, without interpreting it."""
    order, presented = cancellation_order(state), state.presentation
    if not order or order.status != "pending" or not presented:
        return None
    reference = Confirmation(
        action=presented.action,
        proposal_index=presented.proposal_index,
        reply_index=presented.proposal_index + 1,
    )
    if reference != state.confirmed_action and matches_presentation(state, reference):
        return reference
    return None


def proposal_reasons(state: WorkflowState) -> tuple[str, ...]:
    order = cancellation_order(state)
    if not order or order.status != "pending":
        return ()
    reply = confirmation_reply(state)
    presented = state.presentation
    if (
        presented
        and presented.action == state.proposed_action
        and presented.proposal_index == len(state.conversation_history) - 1
        and isinstance(state.conversation_history[-1], AssistantMessage)
        and state.conversation_history[-1].content == presented.question
    ):
        return ()
    # A reply may correct the reason. Keep that option without repeating the proposal.
    return tuple(
        reason
        for reason in get_args(CancelReason)
        if not reply or reason != reply.action.reason
    )


def model_order_read_targets(state: WorkflowState) -> tuple[str, ...]:
    """Return authorized orders whose details have not already been verified."""
    allowed = _allowed_orders(state)
    order = state.order_details
    if (
        order is not None
        and order.user_id == state.customer_id
        and state.session_customer_id in (None, order.user_id)
        and order.order_id in allowed
    ):
        return tuple(order_id for order_id in allowed if order_id != order.order_id)
    return allowed


def model_read_relevant(state: WorkflowState, name: str) -> bool:
    # The bound proposal already has an authorized profile and pending order.
    # A correction can clear those facts and make the reads available again.
    if name in {"get_user_details", "get_order_details"} and confirmation_reply(state):
        return False
    return name != "get_order_details" or bool(model_order_read_targets(state))


def has_order_restriction(state: WorkflowState) -> bool:
    order = cancellation_order(state)
    return bool(order and order.status != "pending")


def intent_function(
    state: WorkflowState,
    *,
    first_customer_decision: bool,
    intent_handling: IntentHandling,
) -> Literal["set_intent", "change_intent"] | None:
    """Return the intent function eligible for this decision."""
    if state.stage not in ("identify", "investigate"):
        return None
    if state.intent is None:
        return "set_intent"
    if not first_customer_decision:
        return None
    return "change_intent" if intent_handling == "intent-split" else "set_intent"


def set_order_available(state: WorkflowState, *, first_customer_decision: bool) -> bool:
    """Allow initial selection and customer-triggered changes to an existing target."""
    return state.stage in ("identify", "investigate") and (
        state.target_order_id is None or first_customer_decision
    )


def information_needed(state: WorkflowState, field: str) -> bool:
    if state.stage == "identify" and field == "identity":
        if state.last_error and state.last_error.code == "read_failed":
            return True
        return not any(
            has_read_evidence(state, name)
            for name in ("find_user_id_by_email", "find_user_id_by_name_zip")
        )
    if state.stage != "investigate":
        return False
    match field:
        case "intent":
            return state.intent is None
        case "order_id":
            return state.intent == "cancel" and state.target_order_id is None
        case "reason":
            order = cancellation_order(state)
            return (
                order is not None
                and order.status == "pending"
                and state.proposed_action is None
            )
        case _:
            return False


def check_communication(
    state: WorkflowState, decision: RequestInformation | Respond
) -> OrderDetails | None:
    """Provide only the verified order needed for a restriction, or reject."""
    valid_stage = (state.stage == "identify" and not state.authenticated) or (
        state.stage == "investigate" and state.authenticated
    )
    if not valid_stage or state.status != "active" or state.pending_tool_call:
        raise ValueError("Cannot communicate a new decision")
    if isinstance(decision, RequestInformation):
        if not information_needed(state, decision.field):
            raise ValueError("Information already supplied or irrelevant")
        return None
    if decision.kind in ("acknowledge", "clarify"):
        return None
    if decision.kind == "order_not_pending" and has_order_restriction(state):
        return cancellation_order(state)
    raise ValueError("Communication unsupported by the current evidence")


def order_change_targets(state: WorkflowState) -> tuple[str, ...]:
    """Preserve profile ordering and limit selection to customer evidence."""
    references = customer_order_references(state)
    if state.customer_details is None:
        return tuple(ref for ref in references if ref != state.target_order_id)
    profile = current_customer_profile(state)
    if not profile:
        return ()
    return tuple(
        order_id
        for order_id in profile.order_ids
        if order_id != state.target_order_id
        and order_id in references
        and _ORDER_ID.fullmatch(order_id)
    )


def correct_order_available(
    state: WorkflowState, *, first_customer_decision: bool
) -> bool:
    return (
        first_customer_decision
        and state.stage in ("identify", "investigate")
        and state.target_order_id is not None
        and state.order_verified
    )


_ORDER_ID = re.compile(r"#[A-Za-z0-9](?:[A-Za-z0-9_-]*[A-Za-z0-9])?")
_BARE_ORDER_ID = r"(?:[0-9]+|W[0-9]{7})"
_CUSTOMER_ORDER_ID = re.compile(
    rf"(?<![\w#@./+%-])(?:{_ORDER_ID.pattern}|{_BARE_ORDER_ID})"
    r"(?![\w#@/+%-]|\.\w)"
)
_ORDER_LABEL = re.compile(
    r"\b(?:order(?:\s+(?:number|id|no\.?))?|cancel|reference|use|meant)"
    r"(?:\s+is)?\s*:?\s*$",
    re.IGNORECASE,
)


class DecisionRejected(ValueError):
    """Fixed diagnostic text and recovery instructions, with no raw arguments."""

    def __init__(self, code: str, reason: str, instruction: str):
        super().__init__(reason)
        self.code = code
        self.instruction = instruction


def normalize_order_reference(reference: str) -> str:
    if _ORDER_ID.fullmatch(reference):
        return reference
    if re.fullmatch(_BARE_ORDER_ID, reference):
        return "#" + reference
    raise DecisionRejected(
        "invalid_order_reference_format",
        "Invalid order reference format.",
        "Use a complete order identifier. Preserve leading zeros and use an advertised canonical ID when available.",
    )


def customer_order_references(state: WorkflowState) -> tuple[str, ...]:
    # A newer order reference supersedes older turns. Subsequent turns without
    # order references, such as identity or reason replies, retain the evidence.
    for message in reversed(state.conversation_history[state.identity_history_start :]):
        if isinstance(message, UserMessage) and isinstance(message.content, str):
            text = message.content
            references = [
                match[0]
                for match in _CUSTOMER_ORDER_ID.finditer(text)
                if not match[0].isdecimal()
                or text.strip().rstrip(".!?") == match[0]
                or _ORDER_LABEL.search(text, 0, match.start())
            ]
            if references:
                return tuple(
                    dict.fromkeys(normalize_order_reference(ref) for ref in references)
                )
    return ()


def check_target(state: WorkflowState, order_id: str) -> str:
    canonical = normalize_order_reference(order_id)
    profile = current_customer_profile(state)
    if state.customer_details is not None and (
        profile is None or canonical not in profile.order_ids
    ):
        raise DecisionRejected(
            "unauthorized_order_reference",
            "The reference is outside the verified profile.",
            "Use an authorized order that matches the customer's request, or ask them to clarify.",
        )
    if canonical in customer_order_references(state):
        return canonical
    raise DecisionRejected(
        "unsupported_order_reference",
        "The current customer evidence does not support this order reference.",
        "Use the complete order reference the customer supplied, or ask which order they mean.",
    )


# Structural checks only. Customer-facing meaning comes from fixed templates.
_ORDER_REFERENCE = re.compile(r"#[a-zA-Z0-9_-]+|\bW[0-9]{7}\b", re.IGNORECASE)
_CUSTOMER_REFERENCE = re.compile(r"\b[a-z]+_[a-z]+_[0-9]+\b", re.IGNORECASE)


def check_customer_text(state: WorkflowState, text: str) -> None:
    if (
        not isinstance(text, str)
        or not text.strip()
        or _CUSTOMER_REFERENCE.search(text)
    ):
        raise ValueError("Unsafe customer response")
    for ref in _ORDER_REFERENCE.findall(text):
        order = _owned_target(state)
        if not order or "#" + ref.removeprefix("#") != order.order_id:
            raise ValueError("Unverified order reference")


def validate_cancellation(
    state: WorkflowState, action: CancellationAction, *, recheck: bool = False
) -> ValidationResult:
    """Bind validation to the exact approval and evidence used for this write."""
    errors = []
    expected_stage = "execute_and_verify" if recheck else "validate"
    if (
        state.status != "active"
        or state.stage != expected_stage
        or state.intent != "cancel"
    ):
        errors.append(
            WorkflowError(code="workflow", message="Cancellation is unavailable.")
        )
    if state.step_count >= state.step_limit:
        errors.append(
            WorkflowError(code="step_limit", message="Step budget exhausted.")
        )
    if (
        state.pending_tool_call
        or state.execution_result
        or any(
            isinstance(result.emitted.call, CancellationAction)
            and result.emitted.call.order_id == action.order_id
            for result in state.completed_actions
        )
    ):
        errors.append(
            WorkflowError(
                code="duplicate",
                message="An outstanding or previous operation blocks this write.",
            )
        )
    # Reparse even an existing frozen model to catch invalid model_copy updates.
    try:
        CancellationAction.model_validate(dict(action))
    except ValueError:
        errors.append(
            WorkflowError(code="arguments", message="Invalid cancellation arguments.")
        )
    order = _owned_target(state)
    if not order or order.order_id != action.order_id:
        errors.append(
            WorkflowError(
                code="ownership", message="Missing authorized order evidence."
            )
        )
    elif order.status != "pending" or order.cancel_reason is not None:
        errors.append(
            WorkflowError(
                code="ineligible", message="Order is not eligible for cancellation."
            )
        )
    elif not order.payment_history or any(
        p.transaction_type != "payment" or not isfinite(p.amount) or p.amount <= 0
        for p in order.payment_history
    ):
        errors.append(
            WorkflowError(
                code="payments", message="Original payments cannot be verified."
            )
        )
    approval = state.confirmed_action
    if (
        not approval
        or any(v.approval == approval for v in state.validation_history.values())
        or approval.action != action
        or not matches_presentation(state, approval)
    ):
        errors.append(
            WorkflowError(
                code="confirmation",
                message="The exact current action requires approval.",
            )
        )
    return ValidationResult(
        action=action,
        errors=tuple(errors),
        presentation=state.presentation,
        approval=approval,
        identity=state.identity,
        profile=state.customer_details,
        before=order,
    )


def execution_in_scope(state: WorkflowState, before: OrderDetails | None) -> bool:
    """Only expose evidence for the currently authorized target."""
    profile = state.customer_details
    return (
        before is not None
        and state.customer_id == before.user_id
        and state.session_customer_id in (None, before.user_id)
        and state.target_order_id == before.order_id
        and profile is not None
        and profile.customer_id == before.user_id
        and before.order_id in profile.order_ids
    )


def matches_write_order(emitted: PendingToolCall, order: OrderDetails) -> bool:
    """Bind a parsed observation to the order and owner authorized at dispatch."""
    return (
        isinstance(emitted.call, CancellationAction)
        and emitted.before is not None
        and order.order_id == emitted.call.order_id == emitted.before.order_id
        and order.user_id == emitted.before.user_id
    )


def verify_effects(emitted: PendingToolCall, order: OrderDetails) -> ExecutionResult:
    """Compare a matched observation to the original attempt, never a later read."""
    before, action = emitted.before, emitted.call
    assert before and isinstance(action, CancellationAction)
    cancelled = order.status == "cancelled" and order.cancel_reason == action.reason
    payments = before.payment_history
    refunds = tuple(
        p.model_copy(update={"transaction_type": "refund"}) for p in payments
    )
    refunded = bool(payments) and order.payment_history == payments + refunds
    intact = (
        before.status == "pending"
        and before.cancel_reason is None
        and order.item_ids == before.item_ids
        and order.product_ids == before.product_ids
    )
    return ExecutionResult(
        emitted=emitted,
        order=order,
        cancellation="verified" if cancelled else "uncertain",
        refund="verified" if refunded else "uncertain",
        outcome="verified" if cancelled and refunded and intact else "uncertain",
    )
