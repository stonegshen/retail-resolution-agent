"""Private workflow state and immutable snapshots of business facts and calls."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
)
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
from tau2.domains.retail.data_model import CancelReason, OrderPaymentType, OrderStatus

NonBlank = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]
Stage = Literal["identify", "investigate", "validate", "execute_and_verify"]
Status = Literal["initialized", "active", "terminated"]
TerminationReason = Literal[
    "completed", "rejected", "cancelled", "failed", "escalated", "step_limit_reached"
]
Intent = Literal["cancel", "unsupported"]
IntentHandling = Literal["intent-legacy", "intent-split"]


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class IdentityEvidence(Snapshot):
    call_id: NonBlank
    customer_id: NonBlank


class CustomerDetails(Snapshot):
    call_id: NonBlank
    customer_id: NonBlank
    order_ids: tuple[NonBlank, ...]


class Payment(Snapshot):
    transaction_type: OrderPaymentType
    payment_method_id: NonBlank
    amount: float


class OrderDetails(Snapshot):
    call_id: NonBlank
    order_id: NonBlank
    user_id: NonBlank
    status: OrderStatus
    item_ids: tuple[NonBlank, ...]  # Repeated IDs preserve purchased quantities.
    product_ids: tuple[NonBlank, ...] = ()
    payment_history: tuple[Payment, ...]
    cancel_reason: CancelReason | None = None


class ProductDetails(Snapshot):
    call_id: NonBlank
    product_id: NonBlank
    name: NonBlank
    item_ids: tuple[NonBlank, ...]


class ItemDetails(Snapshot):
    call_id: NonBlank
    item_id: NonBlank
    available: bool
    price: float
    options: tuple[tuple[str, str], ...]


# Internal call shapes. Only reads can be requested by the model.
class EmailLookup(Snapshot):
    name: Literal["find_user_id_by_email"]
    email: NonBlank


class NameZipLookup(Snapshot):
    name: Literal["find_user_id_by_name_zip"]
    first_name: NonBlank
    last_name: NonBlank
    zip: NonBlank


class UserLookup(Snapshot):
    name: Literal["get_user_details"]
    user_id: NonBlank


class OrderLookup(Snapshot):
    name: Literal["get_order_details"]
    order_id: NonBlank


class ProductLookup(Snapshot):
    name: Literal["get_product_details"]
    product_id: NonBlank


class ItemLookup(Snapshot):
    name: Literal["get_item_details"]
    item_id: NonBlank


IdentityLookup = EmailLookup | NameZipLookup
InvestigationRead = UserLookup | OrderLookup | ProductLookup | ItemLookup
ReadCall = IdentityLookup | InvestigationRead


class CancellationAction(Snapshot):
    name: Literal["cancel_pending_order"]
    order_id: NonBlank
    reason: CancelReason


class Transfer(Snapshot):
    name: Literal["transfer_to_human_agents"]
    summary: NonBlank


class ProposalReference(Snapshot):
    action: CancellationAction
    # Zero-based position in the append-only conversation, independent of tool turns.
    proposal_index: NonNegativeInt


class Presentation(ProposalReference):
    # Preserve the exact text shown, even if templates change later.
    question: NonBlank


class Confirmation(ProposalReference):
    reply_index: NonNegativeInt


class PendingToolCall(Snapshot):
    call_id: NonBlank
    call: ReadCall | CancellationAction | Transfer = Field(discriminator="name")
    stale: bool = False
    read_caller: Literal["llm", "python"] | None = None
    verification_for: NonBlank | None = None
    before: OrderDetails | None = (
        None  # immutable pre-write evidence for reconciliation
    )


EffectStatus = Literal["verified", "failed", "uncertain", "not_applicable"]


class ExecutionResult(Snapshot):
    emitted: PendingToolCall
    outcome: Literal["verified", "failed", "uncertain"]
    cancellation: EffectStatus = "uncertain"
    refund: EffectStatus = "uncertain"
    order: OrderDetails | None = None


class WorkflowError(Snapshot):
    code: NonBlank
    message: NonBlank
    detail_code: NonBlank | None = None
    instruction: NonBlank | None = None


class ValidationResult(Snapshot):
    action: CancellationAction
    errors: tuple[WorkflowError, ...]
    presentation: Presentation | None = None
    approval: Confirmation | None = None
    identity: IdentityEvidence | None = None
    profile: CustomerDetails | None = None
    before: OrderDetails | None = None

    @property
    def valid(self) -> bool:
        return not self.errors


class InferenceRecord(Snapshot):
    stage: Stage
    model: NonBlank
    latency_seconds: float
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    cost_usd: float | None = None
    error: Literal["invalid_output", "provider_error"] | None = None
    decision_type: NonBlank | None = None
    rejection: NonBlank | None = None
    function_name: str | None = None
    redacted_arguments: dict | None = None
    normalized_decision: dict | None = None
    rejection_detail: str | None = None
    feedback: dict[str, str] | None = None
    evidence_retry: NonNegativeInt = 0
    format_retry: NonNegativeInt = 0
    rejection_state: dict[str, str | int | bool | None] | None = None
    confirmation_check: dict | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class WorkflowState(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)

    stage: Stage = "identify"
    status: Status = "initialized"
    step_count: NonNegativeInt = 0
    step_limit: PositiveInt = 50
    session_customer_id: NonBlank | None = None
    identity_history_start: NonNegativeInt = 0
    identity: IdentityEvidence | None = None
    intent: Intent | None = None
    target_order_id: NonBlank | None = None
    missing_information: list[NonBlank] = Field(default_factory=list)
    customer_details: CustomerDetails | None = None
    order_details: OrderDetails | None = None
    product_details: ProductDetails | None = None
    item_details: ItemDetails | None = None

    proposed_action: CancellationAction | None = None
    presentation: Presentation | None = None
    confirmed_action: Confirmation | None = None
    validation_result: ValidationResult | None = None
    validation_history: dict[NonBlank, ValidationResult] = Field(default_factory=dict)
    pending_tool_call: PendingToolCall | None = None
    execution_result: ExecutionResult | None = None
    completed_actions: list[ExecutionResult] = Field(default_factory=list)
    retry_count: NonNegativeInt = 0
    last_error: WorkflowError | None = None
    resolution: NonBlank | None = None
    termination_reason: TerminationReason | None = None

    inferences: list[InferenceRecord] = Field(default_factory=list)
    conversation_history: list[UserMessage | AssistantMessage] = Field(
        default_factory=list
    )
    tool_call_history: list[AssistantMessage | ToolMessage] = Field(
        default_factory=list
    )

    @property
    def customer_id(self) -> str | None:
        return self.identity.customer_id if self.identity else None

    @property
    def authenticated(self) -> bool:
        return self.identity is not None

    @property
    def order_verified(self) -> bool:
        order = self.order_details
        return (
            order is not None
            and order.order_id == self.target_order_id
            and order.user_id == self.customer_id
        )
