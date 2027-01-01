"""Coordinate the cancellation workflow through τ-bench."""

from collections.abc import Callable
from dataclasses import dataclass
from logging import getLogger

from tau2.agent.base_agent import ValidAgentInputMessage, is_valid_agent_history_message
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

from .confirmation_d import (
    Classification,
    ClassificationOutcome,
    ConfirmationClassifier,
    evaluate_classification,
)
from .context import build_context
from .jev import ConsentEvaluation, ConsentState, project_consent_state
from .llm import (
    ConfirmationRoute,
    Decision,
    InterpretConfirmation,
    InterpretProposalReply,
    ProposeAction,
    RequestInformation,
    RequestTool,
    Respond,
    SuggestEscalation,
    UpdateObjective,
    infer,
)
from .state import (
    CancellationAction,
    Confirmation,
    CustomerDetails,
    EmailLookup,
    ExecutionResult,
    IdentityEvidence,
    IntentHandling,
    ItemDetails,
    ItemLookup,
    NameZipLookup,
    OrderDetails,
    OrderLookup,
    PendingToolCall,
    Presentation,
    ProductDetails,
    ProductLookup,
    ReadCall,
    UserLookup,
    WorkflowError,
    WorkflowState,
)
from .tools import (
    Caller,
    Observation,
    parse_order,
    parse_read,
    prepare_cancellation,
    prepare_read,
)
from .validation import (
    DecisionRejected,
    cancellation_order,
    check_communication,
    check_customer_text,
    check_investigation_order,
    check_target,
    confirmation_reply,
    correct_order_available,
    current_customer_profile,
    execution_in_scope,
    has_read_evidence,
    intent_function,
    matches_presentation,
    matches_write_order,
    normalize_order_reference,
    proposal_reasons,
    set_order_available,
    validate_cancellation,
    verify_effects,
)

ConsentVerifier = Callable[[ConsentState], ConsentEvaluation]
logger = getLogger(__name__)


def _record(state: WorkflowState, message: Message) -> None:
    """Keep private tool traffic separate from customer-facing conversation."""
    if isinstance(message, MultiToolMessage):
        for result in message.tool_messages:
            _record(state, result)
        return
    if not is_valid_agent_history_message(message):
        raise ValueError("Unexpected message in agent history")
    if isinstance(message, ToolMessage) or message.is_tool_call():
        state.tool_call_history.append(message.model_copy(deep=True))
    else:
        state.conversation_history.append(message.model_copy(deep=True))


def initialize(message_history: list[Message] | None = None) -> WorkflowState:
    state = WorkflowState()
    for message in message_history or ():
        _record(state, message)
    return state


def _require_active(state: WorkflowState) -> None:
    if state.status != "active":
        raise ValueError("Changes require an active workflow")


def _reset_action(state: WorkflowState, *, withdrawing: bool = False) -> None:
    """Invalidate unsent work. An emitted call survives until reconciliation."""
    pending = state.pending_tool_call
    # A verification read reconciles a write already sent, even after withdrawal.
    if (
        pending
        and isinstance(pending.call, ReadCall)
        and not (withdrawing and pending.verification_for)
    ):
        state.pending_tool_call = pending.model_copy(update={"stale": True})
    state.proposed_action = None
    state.presentation = None
    state.confirmed_action = None
    state.validation_result = None
    state.last_error = None
    state.retry_count = 0
    result = state.execution_result
    if result is not None and result.outcome != "uncertain":
        if result.outcome == "verified" and result not in state.completed_actions:
            state.completed_actions.append(result)
        state.execution_result = None


def _resume_collection(state: WorkflowState) -> None:
    state.stage = "investigate" if state.authenticated else "identify"
    missing = []
    if not state.authenticated:
        missing.append("identity")
    if state.intent is None:
        missing.append("intent")
    if state.intent == "cancel":
        if not state.target_order_id:
            missing.append("order_id")
        if not state.order_verified:
            missing.append("order_details")
        if state.proposed_action is None:
            missing.append("reason")
        if state.confirmed_action is None:
            missing.append("confirmation")
    state.missing_information = missing


def _clear_order(state: WorkflowState) -> None:
    state.order_details = None
    state.product_details = None
    state.item_details = None


def apply_objective_change(state: WorkflowState, decision: UpdateObjective) -> None:
    """Apply an accepted change without trusting customer claims as evidence."""
    _require_active(state)
    match decision.change:
        case "identity_changed":
            # Allow identifiers in the current correction, never earlier turns.
            history = state.conversation_history
            state.identity_history_start = len(history)
            if history and isinstance(history[-1], UserMessage):
                state.identity_history_start -= 1
            state.session_customer_id = state.session_customer_id or state.customer_id
            state.identity = None
            state.customer_details = None
            state.target_order_id = None
            _clear_order(state)
        case "set_intent":
            if state.intent == decision.intent:
                return
            state.intent = decision.intent
            if state.intent != "cancel":
                state.target_order_id = None
                _clear_order(state)
        case "set_order":
            if state.target_order_id == decision.order_id:
                return
            initial_selection = state.target_order_id is None
            state.target_order_id = decision.order_id
            # A permitted lookup may already have retrieved this order before
            # the first selection. A target change always requires fresh facts.
            selected_order = cancellation_order(state) if initial_selection else None
            _clear_order(state)
            state.order_details = selected_order
        case "correct_order":
            _clear_order(state)
        case "withdraw_request":
            _reset_action(state, withdrawing=True)
            state.missing_information = []
            state.resolution = "Customer withdrew the request."
            state.termination_reason = "cancelled"
            state.status = "terminated"
            return
    _reset_action(state)
    _resume_collection(state)


def replace_proposal(state: WorkflowState, action: CancellationAction) -> None:
    """Record an inert proposal. Presentation and approval are separate events."""
    _require_active(state)
    if state.intent != "cancel" or action.order_id != state.target_order_id:
        raise ValueError("Proposal does not match the current objective")
    if state.proposed_action == action:
        return
    _reset_action(state)
    state.proposed_action = action
    _resume_collection(state)


def apply_confirmation(state: WorkflowState, decision: InterpretConfirmation) -> None:
    """Bind an interpretation to a presentation. This never authorizes a write."""
    _require_active(state)
    if decision.interpretation == "approved" and state.stage != "investigate":
        raise ValueError("Approval requires the investigation stage")
    if decision.interpretation != "approved":
        _discard_presentation(state)
        return
    state.confirmed_action = None
    state.validation_result = None
    _resume_collection(state)
    if (
        not state.order_verified
        or state.proposed_action is None
        or state.intent != "cancel"
    ):
        raise ValueError("Approval requires an owned order and current proposal")
    approval = Confirmation(
        action=state.proposed_action,
        proposal_index=decision.proposal_index,
        reply_index=decision.reply_index,
    )
    if not matches_presentation(state, approval):
        raise ValueError(
            "Approval does not match the presented action and latest reply"
        )
    state.confirmed_action = approval
    _resume_collection(state)


def _discard_presentation(state: WorkflowState) -> None:
    """Invalidate confirmation eligibility while retaining the draft and evidence."""
    state.presentation = None
    state.confirmed_action = None
    state.validation_result = None
    _resume_collection(state)


def request_decision(
    state: WorkflowState,
    policy: str,
    tools: list[Tool],
    *,
    proposal_reply_classifier: bool = False,
    independent_confirmation: bool = False,
    allow_format_correction: bool = True,
    first_customer_decision: bool = False,
    intent_handling: IntentHandling = "intent-legacy",
) -> Decision | None:
    """Allow one format correction within the step budget. Never dispatch here."""
    evidence_retry = int(
        state.last_error is not None and state.last_error.code == "invalid_decision"
    )
    for attempt in range(2 if allow_format_correction else 1):
        context = build_context(
            state,
            policy,
            tools,
            correction=attempt > 0,
            proposal_reply_classifier=proposal_reply_classifier,
            independent_confirmation=independent_confirmation,
            first_customer_decision=first_customer_decision,
            intent_handling=intent_handling,
        )
        if not context.tools:
            return None
        state.step_count += 1
        decision, record = infer(context)
        state.inferences.append(
            record.model_copy(
                update={
                    "feedback": context.feedback,
                    "evidence_retry": evidence_retry,
                    "format_retry": attempt,
                }
            )
        )
        if decision is not None:
            if state.last_error and state.last_error.code in {
                "invalid_output",
                "provider_error",
            }:
                state.last_error = None
            return decision
        state.last_error = WorkflowError(
            code=record.error, message="Unable to obtain a valid model decision."
        )
        _trace_rejection_state(state)
        if record.error != "invalid_output" or state.step_count >= state.step_limit:
            break
    return None


def _trace_rejection_state(state: WorkflowState) -> None:
    state.inferences[-1] = state.inferences[-1].model_copy(
        update={
            "rejection_state": {
                "stage": state.stage,
                "status": state.status,
                "step": state.step_count,
                "authenticated": state.authenticated,
                "intent": state.intent,
                "has_profile": current_customer_profile(state) is not None,
                "has_target": state.target_order_id is not None,
                "owned": state.order_verified,
                "has_pending_call": state.pending_tool_call is not None,
                "error": state.last_error.code if state.last_error else None,
                "termination": state.termination_reason,
            }
        }
    )


def _attach_metrics(reply: AssistantMessage, state: WorkflowState, start: int) -> None:
    """Report all model attempts for this invocation once, including retries."""
    attempts = state.inferences[start:]
    if attempts:
        reply.cost = (
            sum(r.cost_usd for r in attempts)
            if all(r.cost_usd is not None for r in attempts)
            else None
        )
        if all(
            r.prompt_tokens is not None and r.completion_tokens is not None
            for r in attempts
        ):
            reply.usage = {
                "prompt_tokens": sum(r.prompt_tokens for r in attempts),
                "completion_tokens": sum(r.completion_tokens for r in attempts),
            }
        reply.generation_time_seconds = sum(r.latency_seconds for r in attempts)


def emit_read(
    state: WorkflowState,
    call: ReadCall,
    caller: Caller,
    tools: list[Tool],
    *,
    inference_start: int | None = None,
) -> tuple[AssistantMessage, WorkflowState]:
    """End a decision step with one registered request for τ-bench to dispatch."""
    pending, message = prepare_read(state, call, caller, tools)
    if state.stage == "execute_and_verify" and state.execution_result:
        pending = pending.model_copy(
            update={"verification_for": state.execution_result.emitted.call_id}
        )
    state.retry_count = 0
    return _register_call(state, pending, message, inference_start), state


def _register_call(
    state: WorkflowState,
    pending: PendingToolCall,
    message: AssistantMessage,
    inference_start: int | None,
) -> AssistantMessage:
    """Commit a single authorized request to workflow state before returning it."""
    if inference_start is not None:
        _attach_metrics(message, state, inference_start)
    if isinstance(pending.call, CancellationAction):
        validation = state.validation_result
        assert validation and validation.valid and pending.before
        pending = pending.model_copy(deep=True)
        state.validation_history[pending.call_id] = validation.model_copy(deep=True)
        state.validation_result = None
        # The pre-write order is now historical. Only a new observation is current.
        _clear_order(state)
    state.pending_tool_call = pending
    state.step_count += 1
    _record(state, message)
    return message


def _apply_read(state: WorkflowState, observation: Observation) -> None:
    state.last_error = None
    match observation:
        case IdentityEvidence():
            if state.session_customer_id not in (None, observation.customer_id):
                state.last_error = WorkflowError(
                    code="different_customer", message="Only one customer per session."
                )
                return
            state.session_customer_id = observation.customer_id
            state.identity = observation
            _resume_collection(state)
        case CustomerDetails():
            state.customer_details = observation
            order = state.order_details
            target_revoked = (
                state.target_order_id is not None
                and state.target_order_id not in observation.order_ids
            )
            if target_revoked:
                state.target_order_id = None
            if target_revoked or (
                order and order.order_id not in observation.order_ids
            ):
                _clear_order(state)
                _reset_action(state)
                _resume_collection(state)
        case OrderDetails():
            previous = state.order_details
            if previous and previous.model_dump(
                exclude={"call_id"}
            ) != observation.model_dump(exclude={"call_id"}):
                _clear_order(state)
                _reset_action(state)
                _resume_collection(state)
            state.order_details = observation
            if state.stage == "investigate":
                _resume_collection(state)
        case ProductDetails():
            state.product_details = observation
        case ItemDetails():
            state.item_details = observation


def _invalidate_failed_read(state: WorkflowState, call: ReadCall) -> None:
    """A failed refresh cannot leave the previous facts usable for authorization."""
    if isinstance(call, UserLookup):
        state.customer_details = None
    if isinstance(call, (UserLookup, OrderLookup)):
        _clear_order(state)
        _reset_action(state)
        _resume_collection(state)
    elif isinstance(call, ProductLookup):
        state.product_details = None
    elif isinstance(call, ItemLookup):
        state.item_details = None


def _observe_cancellation(
    state: WorkflowState, pending: PendingToolCall, message: ToolMessage
) -> None:
    """Match a write or a subsequent verification read to the original snapshot."""
    emitted = pending
    if pending.verification_for:
        previous = state.execution_result
        if (
            not previous
            or previous.outcome != "uncertain"
            or previous.emitted.call_id != pending.verification_for
            or not isinstance(previous.emitted.call, CancellationAction)
            or not isinstance(pending.call, OrderLookup)
            or pending.call.order_id != previous.emitted.call.order_id
        ):
            state.last_error = WorkflowError(
                code="unmatched_verification",
                message="Verification did not match the operation.",
            )
            return
        emitted = previous.emitted

    if not pending.verification_for:
        state.execution_result = ExecutionResult(emitted=emitted, outcome="uncertain")
    # A failed verification read must not erase a valid direct observation.
    if not message.error and not pending.stale:
        try:
            order = parse_order(message.id, message.content or "")
        except ValueError:
            order = None
        if order and matches_write_order(emitted, order):
            if execution_in_scope(state, emitted.before):
                state.order_details = order
            state.execution_result = verify_effects(emitted, order)
            if state.execution_result.outcome == "verified":
                state.last_error = None
                return
    # The pinned environment raises this specific precondition error before
    # touching any payment. Other errors may follow partial business changes.
    if (
        not pending.verification_for
        and message.error
        and message.content == "Error: Non-pending order cannot be cancelled"
    ):
        state.execution_result = ExecutionResult(
            emitted=emitted,
            outcome="failed",
            cancellation="failed",
            refund="not_applicable",
        )
        state.last_error = WorkflowError(
            code="order_changed", message="The order is no longer pending."
        )
        return
    state.last_error = WorkflowError(
        code="unverified_execution",
        message="Cancellation and refund could not be verified.",
    )


def _observe(state: WorkflowState, message: ToolMessage | MultiToolMessage) -> None:
    pending = state.pending_tool_call
    if (
        not pending
        or not isinstance(message, ToolMessage)
        or message.requestor != "assistant"
        or message.id != pending.call_id
    ):
        state.last_error = WorkflowError(
            code="unmatched_result",
            message="Expected one result for the outstanding request.",
        )
        return

    state.pending_tool_call = None
    if isinstance(pending.call, CancellationAction) or pending.verification_for:
        _observe_cancellation(state, pending, message)
        return
    if not isinstance(pending.call, ReadCall):
        state.last_error = WorkflowError(
            code="unsupported_call", message="Unknown operation."
        )
        return
    if pending.stale or state.status == "terminated":
        state.last_error = WorkflowError(
            code="stale_result", message="The request is no longer current."
        )
        return
    if not message.error:
        try:
            observation = parse_read(state, pending, message.content or "")
        except ValueError:
            # Raw validation errors may include private data. Keep them out of feedback.
            pass
        else:
            _apply_read(state, observation)
            return
    _invalidate_failed_read(state, pending.call)
    state.last_error = WorkflowError(
        code="read_failed" if message.error else "invalid_result",
        message="The requested information could not be verified.",
    )


def receive_message(message: ValidAgentInputMessage, state: WorkflowState) -> None:
    """Ingest one input before choosing the single output for this invocation."""
    if state.status == "terminated":
        pending = state.pending_tool_call
        if (
            pending
            and isinstance(message, ToolMessage)
            and message.requestor == "assistant"
            and message.id == pending.call_id
        ):
            _record(state, message)
            _observe(state, message)
        return

    state.status = "active"
    state.step_count += 1
    if isinstance(message, UserMessage):
        _record(state, message)
        return

    results = (
        message.tool_messages if isinstance(message, MultiToolMessage) else [message]
    )
    for result in results:
        if result.requestor == "assistant":
            _record(state, result)
    _observe(state, message)


_IDENTIFY = (
    "To verify your identity, could you provide your email address "
    "or your first name, last name and ZIP code?"
)
_FAILED = "I couldn't safely continue this request. I haven't made any changes."
_CLARIFY = "Could you clarify what you'd like me to do?"
_DECLINED = "I won't proceed with that cancellation. What would you like to do instead?"
_STOPPED = "I've stopped the request. No changes were made."


def render_confirmation(action: CancellationAction) -> str:
    return (
        f"Would you like me to cancel order {action.order_id}? "
        f"The cancellation reason is “{action.reason}”. Please confirm yes or no."
    )


def _render_restriction(order: OrderDetails) -> str:
    if order.status == "delivered":
        return f"Order {order.order_id} has already been delivered and cannot be cancelled."
    return f"Order {order.order_id} is no longer pending and cannot be cancelled."


def _render_communication(
    decision: RequestInformation | Respond, order: OrderDetails | None
) -> str:
    match decision:
        case RequestInformation(field="identity"):
            return _IDENTIFY
        case RequestInformation(field="intent"):
            return "How can I help with your order?"
        case RequestInformation(field="order_id"):
            return "Which order would you like to cancel?"
        case RequestInformation(field="reason"):
            return "Was the order placed by mistake, or is it no longer needed?"
        case Respond(kind="acknowledge"):
            return "Thank you. Is there anything else I can help you with?"
        case Respond(kind="clarify"):
            return _CLARIFY
        case Respond(kind="order_not_pending") if order:
            return _render_restriction(order)
    raise ValueError("Unknown communication option")


def _present(state: WorkflowState, action: CancellationAction) -> str:
    check_investigation_order(state, action)
    replace_proposal(state, action)
    state.presentation = Presentation(
        action=action,
        proposal_index=len(state.conversation_history),
        question=render_confirmation(action),
    )
    return state.presentation.question


@dataclass(frozen=True)
class _ConfirmationGrant:
    binding: Confirmation
    projection: ConsentState


def _trace_confirmation(state: WorkflowState, **updates: object) -> None:
    record = state.inferences[-1]
    trace = record.confirmation_check or {}
    state.inferences[-1] = record.model_copy(
        update={"confirmation_check": trace | updates}
    )


def _start_cancellation(
    state: WorkflowState,
    action: CancellationAction,
    tools: list[Tool],
    start: int,
    *,
    independent_confirmation: bool,
    grant: _ConfirmationGrant | None,
) -> str | AssistantMessage:
    """Validate and emit in the approval invocation, without another inference."""
    if independent_confirmation:
        if (
            grant is None
            or grant.binding != state.confirmed_action
            or grant.binding.action != action
            or not matches_presentation(state, grant.binding)
            or state.presentation.question != grant.projection.confirmation_question
            or state.conversation_history[grant.binding.reply_index].content
            != grant.projection.customer_reply
        ):
            _trace_confirmation(state, write_status="missing_or_stale_authorization")
            _discard_presentation(state)
            return _CLARIFY
        _trace_confirmation(
            state, write_status="business_validation", attempted_action=action.name
        )
    state.stage = "validate"
    if state.step_count < state.step_limit:
        state.step_count += 1
    result = validate_cancellation(state, action)
    state.validation_result = result
    if not result.valid:
        if independent_confirmation:
            _trace_confirmation(
                state,
                write_status="business_veto",
                business_blockers=[error.code for error in result.errors],
            )
        state.last_error = result.errors[0]
        state.confirmed_action = None
        state.presentation = None
        _resume_collection(state)
        if state.step_count >= state.step_limit:
            state.status = "terminated"
            state.termination_reason = "step_limit_reached"
            state.resolution = _FAILED
        return _FAILED
    state.stage = "execute_and_verify"
    try:
        pending, message = prepare_cancellation(state, tools)
    except ValueError:
        if independent_confirmation:
            _trace_confirmation(state, write_status="emission_blocked")
        state.validation_result = None
        state.last_error = WorkflowError(
            code="write_blocked", message="Unable to issue the validated request."
        )
        state.status = "terminated"
        state.termination_reason = "failed"
        state.resolution = _FAILED
        return _FAILED
    state.retry_count = 0
    state.last_error = None
    emitted = _register_call(state, pending, message, start)
    if independent_confirmation:
        _trace_confirmation(
            state, write_status="emitted", write_call_id=pending.call_id
        )
    return emitted


def _bound_confirmation_action(
    state: WorkflowState,
    decision: InterpretConfirmation | InterpretProposalReply | ConfirmationRoute,
) -> CancellationAction:
    reference = confirmation_reply(state)
    if (
        reference is None
        or state.presentation.question != render_confirmation(reference.action)
        or reference.proposal_index != decision.proposal_index
        or reference.reply_index != decision.reply_index
    ):
        raise ValueError("No current confirmation question and reply")
    action = reference.action
    check_investigation_order(state, action)
    return action


def _classify_bound_reply(
    state: WorkflowState,
    decision: ConfirmationRoute,
    classifier: ConfirmationClassifier,
) -> tuple[ClassificationOutcome | None, _ConfirmationGrant | None]:
    _trace_confirmation(
        state,
        proposal_index=decision.proposal_index,
        reply_index=decision.reply_index,
        jev_invoked=False,
    )
    try:
        action = _bound_confirmation_action(state, decision)
    except ValueError:
        _trace_confirmation(state, status="invalid_binding")
        return None, None
    binding = Confirmation(
        action=action,
        proposal_index=decision.proposal_index,
        reply_index=decision.reply_index,
    )
    projection = project_consent_state(state)
    if projection is None or state.step_count >= state.step_limit:
        _trace_confirmation(state, status="confirmation_unavailable")
        return None, None
    _trace_confirmation(
        state,
        jev_invoked=True,
        transaction={"name": action.name, "reason": action.reason},
    )
    try:
        result = classifier.infer(projection)
    except Exception:  # noqa: BLE001 - Any classifier failure blocks the write.
        logger.warning("Independent confirmation classifier failed")
        _trace_confirmation(state, status="provider_failure")
        return None, None
    if not isinstance(result, Classification):
        _trace_confirmation(state, status="invalid_classification")
        return None, None
    _trace_confirmation(state, classification=result.model_dump(mode="json"))
    if (
        confirmation_reply(state) != binding
        or project_consent_state(state) != projection
    ):
        _trace_confirmation(state, status="binding_changed")
        return None, None
    outcome = evaluate_classification(
        result, classifier.routing_thresholds, classifier.authorization_thresholds
    )
    grant = (
        _ConfirmationGrant(binding, projection)
        if outcome.authorization.passed
        else None
    )
    _trace_confirmation(
        state,
        status="evaluated",
        authorization=outcome.authorization.model_dump(mode="json"),
        routing=outcome.routing.model_dump(mode="json") if outcome.routing else None,
    )
    return outcome, grant


def _interpret(
    state: WorkflowState,
    decision: InterpretConfirmation,
    tools: list[Tool],
    start: int,
    *,
    consent_verifier: ConsentVerifier | None = None,
    independent_confirmation: bool = False,
    grant: _ConfirmationGrant | None = None,
) -> str | AssistantMessage:
    action = _bound_confirmation_action(state, decision)
    if decision.interpretation == "approved" and consent_verifier is not None:
        if state.step_count >= state.step_limit:
            _discard_presentation(state)
            state.status = "terminated"
            state.termination_reason = "step_limit_reached"
            state.resolution = _FAILED
            return _FAILED
        projection = project_consent_state(state)
        if projection is None or state.stage != "investigate":
            raise ValueError("No current confirmation to verify")
        try:
            verdict = consent_verifier(projection)
        except Exception:  # noqa: BLE001 - Any verifier failure blocks the write.
            # No provider or application detail belongs in the customer reply.
            logger.warning("Consent verifier failed before returning a verdict")
            verdict = None
        if project_consent_state(state) != projection:
            _discard_presentation(state)
            return _CLARIFY
        if (
            not isinstance(verdict, ConsentEvaluation)
            or not verdict.passed
            or verdict.blockers
            or verdict.technical_failure
        ):
            _discard_presentation(state)
            return _present(state, action)
    apply_confirmation(state, decision)
    if decision.interpretation == "approved":
        return _start_cancellation(
            state,
            action,
            tools,
            start,
            independent_confirmation=independent_confirmation,
            grant=grant,
        )
    if decision.interpretation == "ambiguous":
        return _present(state, action)
    return _DECLINED


_READ_UNAVAILABLE = "I couldn't verify that information. Could you check the details?"


def _collect_profile(
    state: WorkflowState, tools: list[Tool], start: int
) -> str | AssistantMessage | None:
    if (
        state.status != "active"
        or state.stage != "investigate"
        or state.intent != "cancel"
        or not state.customer_id
        or current_customer_profile(state) is not None
        or state.pending_tool_call
        or state.step_count >= state.step_limit
    ):
        return None
    try:
        message, _ = emit_read(
            state,
            UserLookup(name="get_user_details", user_id=state.customer_id),
            "python",
            tools,
            inference_start=start,
        )
    except ValueError:
        state.last_error = WorkflowError(
            code="read_failed", message="The customer profile could not be requested."
        )
        return _READ_UNAVAILABLE
    return message


def _collect_selected_order(
    state: WorkflowState, tools: list[Tool], start: int
) -> str | AssistantMessage | None:
    """Prepare the read for a target just accepted by the orchestrator."""
    target = state.target_order_id
    if (
        not target
        or state.stage != "investigate"
        or state.intent != "cancel"
        or state.step_count >= state.step_limit
        or cancellation_order(state) is not None
        or not has_read_evidence(state, "get_order_details")
    ):
        return None
    try:
        message, _ = emit_read(
            state,
            OrderLookup(name="get_order_details", order_id=target),
            "python",
            tools,
            inference_start=start,
        )
    except ValueError:
        state.last_error = WorkflowError(
            code="read_failed", message="The selected order could not be requested."
        )
        return _READ_UNAVAILABLE
    return message


def _decide(
    state: WorkflowState,
    policy: str,
    tools: list[Tool],
    *,
    customer_input: bool,
    intent_handling: IntentHandling,
    proposal_reply_classifier: bool = False,
    consent_verifier: ConsentVerifier | None = None,
    confirmation_classifier: ConfirmationClassifier | None = None,
) -> str | AssistantMessage:
    """Apply internal decisions until one question, reply or read is ready."""
    rejected = False
    delegated = False
    declined: CancellationAction | None = None
    start = len(state.inferences)
    # Up to four internal decisions, each with at most one format correction.
    for decision_index in range(4):
        if state.step_count >= state.step_limit:
            break
        first_customer_decision = customer_input and decision_index == 0
        decision = request_decision(
            state,
            policy,
            tools,
            proposal_reply_classifier=proposal_reply_classifier and not delegated,
            independent_confirmation=confirmation_classifier is not None
            and not delegated,
            allow_format_correction=not delegated,
            first_customer_decision=first_customer_decision,
            intent_handling=intent_handling,
        )
        if decision is None:
            break
        try:
            match decision:
                case ConfirmationRoute():
                    if confirmation_classifier is None or delegated:
                        raise ValueError("Independent confirmation is unavailable")
                    outcome, grant = _classify_bound_reply(
                        state, decision, confirmation_classifier
                    )
                    if grant is not None:
                        return _interpret(
                            state,
                            InterpretConfirmation(
                                decision_type="interpret_confirmation",
                                interpretation="approved",
                                proposal_index=decision.proposal_index,
                                reply_index=decision.reply_index,
                            ),
                            tools,
                            start,
                            independent_confirmation=True,
                            grant=grant,
                        )
                    route = outcome.routing if outcome is not None else None
                    action = state.proposed_action
                    if route is not None and route.decline_proposal:
                        state.proposed_action = None
                    _discard_presentation(state)
                    if route is None:
                        return _CLARIFY
                    match route.destination:
                        case "reconfirm" if action is not None:
                            return _present(state, action)
                        case "decline":
                            return _DECLINED
                        case "terminate":
                            apply_objective_change(
                                state,
                                UpdateObjective(
                                    decision_type="update_objective",
                                    change="withdraw_request",
                                ),
                            )
                            return _STOPPED
                        case "investigate":
                            declined = action if route.decline_proposal else None
                            delegated = True
                            continue
                        case _:
                            return _CLARIFY
                case InterpretProposalReply():
                    if not proposal_reply_classifier or delegated:
                        raise ValueError("Proposal classification is unavailable")
                    if decision.interpretation in (
                        "interrupted",
                        "rejected_and_interrupted",
                    ):
                        _bound_confirmation_action(state, decision)
                        # Scoped rejection and interruption both consume the presentation.
                        # The draft and verified facts are still available to investigation.
                        _discard_presentation(state)
                        delegated = True
                        continue
                    return _interpret(
                        state,
                        InterpretConfirmation(
                            decision_type="interpret_confirmation",
                            interpretation=decision.interpretation,
                            proposal_index=decision.proposal_index,
                            reply_index=decision.reply_index,
                        ),
                        tools,
                        start,
                    )
                case RequestTool():
                    if state.step_count >= state.step_limit:
                        break
                    call = decision.call
                    if isinstance(call, OrderLookup):
                        call = call.model_copy(
                            update={
                                "order_id": normalize_order_reference(call.order_id)
                            }
                        )
                    message, _ = emit_read(
                        state, call, "llm", tools, inference_start=start
                    )
                    return message
                case UpdateObjective():
                    if decision.change == "set_intent":
                        expected = intent_function(
                            state,
                            first_customer_decision=first_customer_decision,
                            intent_handling=intent_handling,
                        )
                        if (
                            expected is None
                            or state.inferences[-1].function_name != expected
                        ):
                            raise DecisionRejected(
                                "intent_change_unavailable",
                                "The objective cannot be reconsidered during this decision.",
                                "Continue with the recorded objective or ask the customer for clarification.",
                            )
                    if (
                        decision.change == "correct_order"
                        and not correct_order_available(
                            state, first_customer_decision=first_customer_decision
                        )
                    ):
                        raise DecisionRejected(
                            "order_correction_unavailable",
                            "Order evidence cannot be invalidated during this decision.",
                            "Continue with the current order or ask the customer for clarification.",
                        )
                    if decision.change == "set_order" and not set_order_available(
                        state, first_customer_decision=first_customer_decision
                    ):
                        raise DecisionRejected(
                            "order_change_unavailable",
                            "The selected order cannot be reconsidered during this decision.",
                            "Continue with the selected order or ask the customer for clarification.",
                        )
                    if decision.change == "set_order":
                        canonical = check_target(state, decision.order_id)
                        decision = decision.model_copy(update={"order_id": canonical})
                    if (
                        decision.change == "set_order"
                        and state.target_order_id == decision.order_id
                    ) or (
                        decision.change == "set_intent"
                        and state.intent == decision.intent
                    ):
                        raise DecisionRejected(
                            "objective_already_recorded",
                            "Objective already recorded.",
                            "Keep the recorded objective and continue. Change it only when the customer requests a different intent or order.",
                        )
                    apply_objective_change(state, decision)
                    if state.status == "terminated":
                        return _STOPPED
                    if decision.change == "identity_changed":
                        return _IDENTIFY
                    if profile_request := _collect_profile(state, tools, start):
                        return profile_request
                    if decision.change == "set_order" and (
                        order_request := _collect_selected_order(state, tools, start)
                    ):
                        return order_request
                    if not delegated:
                        continue
                case ProposeAction():
                    if decision.action.reason not in proposal_reasons(state):
                        raise ValueError("A new proposal is unavailable")
                    action = decision.action.model_copy(
                        update={
                            "order_id": normalize_order_reference(
                                decision.action.order_id
                            )
                        }
                    )
                    if action == declined:
                        raise ValueError("The customer declined this proposal")
                    return _present(state, action)
                case InterpretConfirmation():
                    if confirmation_classifier is not None:
                        raise ValueError(
                            "Luna cannot authorize a Configuration D reply"
                        )
                    return _interpret(
                        state, decision, tools, start, consent_verifier=consent_verifier
                    )
                case RequestInformation() | Respond():
                    evidence = check_communication(state, decision)
                    if (
                        isinstance(decision, RequestInformation)
                        and decision.field == "order_id"
                        and (profile_request := _collect_profile(state, tools, start))
                    ):
                        return profile_request
                    return _render_communication(decision, evidence)
                case SuggestEscalation():
                    return "I can help with pending order cancellations here. I can't transfer this conversation."
        except ValueError as exc:
            if not isinstance(exc, DecisionRejected):
                exc = DecisionRejected(
                    f"{decision.decision_type}_unavailable",
                    "The decision could not be applied with current evidence.",
                    "Choose a permitted decision supported by the current objective and evidence, or ask for clarification.",
                )
            state.inferences[-1] = state.inferences[-1].model_copy(
                update={"rejection": exc.code, "rejection_detail": str(exc)}
            )
            state.last_error = WorkflowError(
                code="invalid_decision",
                message=str(exc),
                detail_code=exc.code,
                instruction=exc.instruction,
            )
            _trace_rejection_state(state)
            if rejected or delegated:
                break
            rejected = True
        if delegated:
            break
    if delegated and state.step_count < state.step_limit:
        return _CLARIFY
    if state.step_count >= state.step_limit:
        state.last_error = WorkflowError(
            code="step_limit", message="Workflow step limit reached."
        )
    elif state.last_error is None:
        state.last_error = WorkflowError(
            code="decision_limit", message="Internal decision limit reached."
        )
    state.status = "terminated"
    state.termination_reason = (
        "step_limit_reached" if state.step_count >= state.step_limit else "failed"
    )
    state.resolution = _FAILED
    if (
        len(state.inferences) > start
        and state.inferences[-1].rejection_state is not None
    ):
        _trace_rejection_state(state)
    return _FAILED


_UNCERTAIN = (
    "I couldn't verify both the cancellation and the refund. "
    "Please check the order and payment status before trying again."
)


def _render_success(order: OrderDetails) -> str:
    return (
        f"Order {order.order_id} has been cancelled. "
        "The order shows a refund to the original payment method."
    )


def _after_execution(
    state: WorkflowState,
    pending: PendingToolCall,
    tools: list[Tool],
) -> str | AssistantMessage:
    """Never repeat a mutation. Resolve an ambiguous response by reading the same order."""
    result = state.execution_result
    closed = state.status == "terminated"
    before = result.emitted.before if result else None
    in_scope = execution_in_scope(state, before)
    if result and result.outcome == "verified":
        state.completed_actions.append(result)
        text = _render_success(result.order) if in_scope else "This session has ended."
        reason = "completed"
    elif result and result.outcome == "failed":
        text = "The order is no longer pending. I couldn't cancel it."
        if not closed and in_scope:
            _clear_order(state)
            state.confirmed_action = state.presentation = state.proposed_action = None
            state.validation_result = None
            _resume_collection(state)
            return text
        reason = "failed"
        if not in_scope:
            text = "I couldn't complete the request."
    else:
        if (
            not closed
            and in_scope
            and state.stage == "execute_and_verify"
            and state.step_count < state.step_limit
            and not pending.verification_for
        ):
            try:
                request, _ = emit_read(
                    state,
                    OrderLookup(name="get_order_details", order_id=before.order_id),
                    "python",
                    tools,
                )
            except ValueError:
                pass
            else:
                return request
        text = _UNCERTAIN
        if in_scope and result and result.cancellation == "verified":
            text = "Your order is marked as cancelled. "
            if result.refund == "verified":
                text += "The order shows a refund, but I couldn't verify the original items."
            else:
                text += "I couldn't verify whether the refund was issued."
        elif in_scope and result and result.refund == "verified":
            text = "The order shows a refund. I couldn't verify the requested cancellation."
        reason = (
            "step_limit_reached" if state.step_count >= state.step_limit else "failed"
        )
    if not closed:
        state.status = "terminated"
        state.termination_reason = reason
    state.resolution = text
    state.missing_information = []
    return text


def handle_message(
    message: ValidAgentInputMessage,
    state: WorkflowState,
    *,
    policy: str = "",
    tools: list[Tool] | None = None,
    proposal_reply_classifier: bool = False,
    consent_verifier: ConsentVerifier | None = None,
    confirmation_classifier: ConfirmationClassifier | None = None,
    intent_handling: IntentHandling = "intent-legacy",
) -> tuple[AssistantMessage, WorkflowState]:
    if consent_verifier is not None and proposal_reply_classifier:
        raise ValueError("Experimental consent verification requires Configuration B")
    if confirmation_classifier is not None and (
        consent_verifier is not None or proposal_reply_classifier
    ):
        raise ValueError("Configuration D cannot be combined with C or the Jev veto")
    first = state.status == "initialized"
    pending = state.pending_tool_call
    start = len(state.inferences)
    retries = state.retry_count
    receive_message(message, state)
    # Retry only the same correlated, transiently failed read. The original
    # caller's stage, evidence and argument gates must still hold.
    if (
        pending
        and not pending.stale
        and isinstance(pending.call, ReadCall)
        and pending.read_caller
        and state.pending_tool_call is None
        and state.status == "active"
        and isinstance(message, ToolMessage)
        and message.error
        and message.content in {"Error: Timeout", "Error: Request timed out"}
    ):
        state.retry_count = retries
        if retries == 0:
            try:
                retry, _ = emit_read(
                    state, pending.call, pending.read_caller, tools or []
                )
            except ValueError:
                pass
            else:
                state.retry_count = 1
                return retry, state
    if (
        pending
        and state.pending_tool_call is None
        and isinstance(message, ToolMessage)
        and (isinstance(pending.call, CancellationAction) or pending.verification_for)
    ):
        output = _after_execution(state, pending, tools or [])
    elif state.status == "terminated":
        return AssistantMessage.text("This session has ended.", cost=0.0), state
    elif state.pending_tool_call or state.stage in ("validate", "execute_and_verify"):
        output = "I'm unable to confirm the outcome yet."
    elif state.step_count >= state.step_limit:
        state.status = "terminated"
        state.termination_reason = "step_limit_reached"
        state.resolution = output = _FAILED
    elif isinstance(message, (ToolMessage, MultiToolMessage)) and state.last_error:
        output = (
            "I couldn't verify that account. " + _IDENTIFY
            if not state.authenticated
            else _READ_UNAVAILABLE
        )
    elif (
        pending
        and isinstance(pending.call, (EmailLookup, NameZipLookup))
        and isinstance(message, ToolMessage)
        and (profile_request := _collect_profile(state, tools or [], start))
    ):
        output = profile_request
    elif (
        pending
        and isinstance(pending.call, OrderLookup)
        and isinstance(message, ToolMessage)
        and (order := cancellation_order(state))
        and order.call_id == pending.call_id
        and order.status != "pending"
    ):
        # This fresh result already settles the customer's cancellation request.
        output = _render_restriction(order)
    elif (
        first
        and not state.authenticated
        and not (
            has_read_evidence(state, "find_user_id_by_email")
            or has_read_evidence(state, "find_user_id_by_name_zip")
        )
    ):
        output = _IDENTIFY
    elif not tools or not policy.strip():
        output = "I can't access the retail service right now."
    else:
        output = _decide(
            state,
            policy,
            tools,
            customer_input=isinstance(message, UserMessage),
            intent_handling=intent_handling,
            proposal_reply_classifier=proposal_reply_classifier,
            consent_verifier=consent_verifier,
            confirmation_classifier=confirmation_classifier,
        )
    if (
        state.last_error
        and state.last_error.code == "invalid_decision"
        and state.status == "active"
    ):
        state.last_error = None
    if isinstance(output, AssistantMessage):
        return output, state
    check_customer_text(state, output)
    reply = AssistantMessage.text(output, cost=0.0)
    _attach_metrics(reply, state, start)
    _record(state, reply)
    return reply, state
