"""One stage-permitted native function per model decision."""

import json
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Literal, Self, get_args

import litellm
from openai import APIError
from pydantic import Field, NonNegativeInt, ValidationError, model_validator

from .model import chat_options, model_name
from .state import (
    CancellationAction,
    IdentityLookup,
    InferenceRecord,
    Intent,
    IntentHandling,
    InvestigationRead,
    NonBlank,
    ReadCall,
    Snapshot,
    Stage,
)


class RequestTool(Snapshot):
    decision_type: Literal["request_tool"]
    call: ReadCall = Field(discriminator="name")


class RequestInformation(Snapshot):
    decision_type: Literal["request_information"]
    field: Literal["identity", "intent", "order_id", "reason"]


class IdentityRequest(RequestInformation):
    field: Literal["identity"]


class InvestigationRequest(RequestInformation):
    field: Literal["intent", "order_id", "reason"]


class UpdateObjective(Snapshot):
    decision_type: Literal["update_objective"]
    change: Literal[
        "set_intent",
        "set_order",
        "identity_changed",
        "correct_order",
        "withdraw_request",
    ]
    intent: Intent | None = None
    order_id: NonBlank | None = None

    @model_validator(mode="after")
    def check_change(self) -> Self:
        if (self.change == "set_intent") != (self.intent is not None):
            raise ValueError("Only set_intent requires an intent")
        if (self.change == "set_order") != (self.order_id is not None):
            raise ValueError("Only set_order requires an order ID")
        return self


class ProposeAction(Snapshot):
    decision_type: Literal["propose_action"]
    action: CancellationAction


class InterpretConfirmation(Snapshot):
    decision_type: Literal["interpret_confirmation"]
    interpretation: Literal["approved", "rejected", "withdrawn", "ambiguous"]
    proposal_index: NonNegativeInt
    reply_index: NonNegativeInt


class ConfirmationRoute(Snapshot):
    decision_type: Literal["route_confirmation"]
    proposal_index: NonNegativeInt
    reply_index: NonNegativeInt


class InterpretProposalReply(Snapshot):
    decision_type: Literal["interpret_proposal_reply"]
    interpretation: Literal[
        "approved", "rejected", "ambiguous", "interrupted", "rejected_and_interrupted"
    ]
    proposal_index: NonNegativeInt
    reply_index: NonNegativeInt


class Respond(Snapshot):
    decision_type: Literal["respond"]
    kind: Literal["acknowledge", "clarify", "order_not_pending"]


class IdentityResponse(Respond):
    kind: Literal["acknowledge", "clarify"]


class OutcomeResponse(Respond):
    kind: Literal["acknowledge"]


class SuggestEscalation(Snapshot):
    decision_type: Literal["suggest_escalation"]
    reason: NonBlank
    summary: NonBlank


IdentifyInternal = (
    IdentityRequest | UpdateObjective | IdentityResponse | SuggestEscalation
)
InvestigateInternal = (
    InvestigationRequest
    | UpdateObjective
    | Respond
    | SuggestEscalation
    | ProposeAction
    | InterpretConfirmation
)
IdentifyDecision = IdentifyInternal | RequestTool
InvestigateDecision = InvestigateInternal | RequestTool
Decision = Annotated[
    RequestTool
    | RequestInformation
    | UpdateObjective
    | Respond
    | SuggestEscalation
    | ProposeAction
    | InterpretConfirmation
    | ConfirmationRoute
    | InterpretProposalReply,
    Field(discriminator="decision_type"),
]


# Derive provider names from the same Literal fields used for typed validation.
_INTERNAL = {
    stage: {
        get_args(cls.model_fields["decision_type"].annotation)[0]: cls for cls in models
    }
    for stage, models in {
        "identify": get_args(IdentifyInternal),
        "investigate": get_args(InvestigateInternal),
        "execute_and_verify": (OutcomeResponse,),
    }.items()
}
_INTERNAL_DESCRIPTIONS = {
    "request_information": (
        "Ask the customer for specific missing information required to advance the workflow. "
        "Also use when the customer asks what information they must provide."
    ),
    "respond": (
        "Provide an acknowledgment, clarification, or supported business explanation. "
        "Use acknowledgment only when no actionable customer input requires processing. "
        "Do not use acknowledgment to handle confirmation replies, conditional consent, "
        "objective changes, corrections, or withdrawal."
    ),
    "suggest_escalation": (
        "Recommend human assistance when appropriate under the applicable policy."
    ),
    "propose_action": (
        "Propose a complete business operation for customer confirmation. "
        "This does not authorize or execute the operation."
    ),
    "interpret_confirmation": (
        "Interpret a customer's response to an outstanding action proposal. Classify approval, "
        "rejection, uncertainty, conditional consent, or withdrawal of confirmation. "
        "Withdrawal of confirmation leaves the broader customer objective active. If the customer "
        "explicitly changes their objective or ends the entire request, use `set_intent` or "
        "`withdraw_request` instead."
    ),
}
# Each entry specifies its only provider argument and its model-facing description.
_OBJECTIVE_CHANGES = {
    "change_intent": "set_intent",
    "dispute_order_details": "correct_order",
}

_OBJECTIVE_FUNCTIONS = {
    "set_intent": (
        "intent",
        (
            "Establish or replace the customer's business objective, including when the customer "
            "requests a different operation while confirmation is pending. Use `unsupported` when "
            "the new objective falls outside the currently supported workflow. Do not restate "
            "an unchanged objective or use this function for ordinary confirmation replies."
        ),
    ),
    "change_intent": (
        "intent",
        (
            "Replace the current objective only when the customer's latest message expresses a "
            "different goal. Supplying requested information, correcting an order ID, providing "
            "a cancellation reason, or continuing the existing request does not constitute an objective change."
        ),
    ),
    "set_order": (
        "order_id",
        (
            "Select the customer's intended order when the target is unknown or changes. "
            "Use interpret_confirmation when the customer is replying to the existing proposal."
        ),
    ),
    "identity_changed": (
        None,
        (
            "Restart identification when the customer corrects whose account or identity "
            "should be used. Provide new identifiers through the permitted lookup functions."
        ),
    ),
    "dispute_order_details": (
        None,
        (
            "Use when the customer disputes the accuracy of retrieved information about "
            "the currently selected order. If the customer identifies a different order "
            "to cancel, use set_order instead."
        ),
    ),
    "withdraw_request": (
        None,
        (
            "End the entire customer service request when the customer explicitly no longer wants "
            "assistance. This terminates the workflow, including any outstanding unsent proposal. "
            "Rejecting a specific proposal or changing the requested operation does not necessarily "
            "constitute withdrawal of the entire request."
        ),
    ),
}
_READ_NAMES = {
    stage: {get_args(cls.model_fields["name"].annotation)[0] for cls in get_args(reads)}
    for stage, reads in {
        "identify": IdentityLookup,
        "investigate": InvestigationRead,
    }.items()
}


@dataclass(frozen=True)
class ModelInput:
    stage: Stage
    messages: list[dict[str, str]]
    tools: list[dict]
    feedback: dict[str, str] | None = None
    independent_confirmation: bool = False


def _strict_parameters(schema: dict) -> None:
    """Close each object and require explicit nulls for unused nullable fields."""
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        schema["required"] = list(schema["properties"])
    schema.pop("default", None)
    if "const" in schema:
        schema["enum"] = [schema.pop("const")]
    for key in ("properties", "$defs"):
        for child in schema.get(key, {}).values():
            _strict_parameters(child)
    for child in schema.get("anyOf", []):
        _strict_parameters(child)


def proposal_reply_function() -> dict:
    parameters = InterpretProposalReply.model_json_schema()
    del parameters["properties"]["decision_type"]
    _strict_parameters(parameters)
    return {
        "type": "function",
        "function": {
            "name": "interpret_proposal_reply",
            "strict": True,
            "description": (
                "Classify the latest customer reply to the exact outstanding proposal using "
                "its original proposal and reply indices. Approved means explicit, unconditional "
                "consent with no additional question, correction, condition, or workflow change "
                "(‘Yes, cancel it.’). Rejected means explicit refusal of only that proposal with "
                "no other actionable request (‘No.’ or ‘No, please keep my order.’). Ambiguous "
                "means uncertainty, hesitation, conditional consent, or an unclear judgment "
                "(‘Maybe.’ or ‘Only if I get an immediate refund.’). Interrupted means a question, "
                "correction, withdrawal of the whole request, change of objective, or other "
                "actionable interruption (‘When will I get my refund?’, ‘Yes, but when will I get "
                "my refund?’, ‘Actually, I no longer need it.’, ‘Cancel order #B instead.’, or "
                "‘Stop the entire request.’). Rejected and interrupted means explicit refusal "
                "of the proposal plus another actionable request (‘No, return it instead.’). "
                "A legitimate interruption takes precedence over affirmative wording. "
                "Only unconditional approval without an interruption can proceed to validation."
            ),
            "parameters": parameters,
        },
    }


def confirmation_route_function() -> dict:
    parameters = ConfirmationRoute.model_json_schema()
    del parameters["properties"]["decision_type"]
    _strict_parameters(parameters)
    return {
        "type": "function",
        "function": {
            "name": "interpret_confirmation",
            "strict": True,
            "description": (
                "Submit the latest customer reply to the exact outstanding proposal for "
                "independent interpretation by Python and Jev. Supply the original proposal "
                "and reply indices. Do not classify the reply or authorize the transaction."
            ),
            "parameters": parameters,
        },
    }


def provider_functions(
    stage: Stage,
    reads: list[dict],
    *,
    hidden: frozenset[str] = frozenset(),
    choices: dict[str, dict[str, tuple[str, ...]]] | None = None,
    intent_handling: IntentHandling = "intent-legacy",
) -> list[dict]:
    """Combine authorized upstream schemas and local decisions without binding handlers."""
    if stage not in _INTERNAL:
        raise ValueError("Stage does not allow inference")
    functions = deepcopy(reads)
    for entry in functions:
        if entry["function"]["name"] not in _READ_NAMES.get(stage, set()):
            raise ValueError("Unexpected business function")
    models = _INTERNAL[stage].copy()
    if "update_objective" in models:
        model = models.pop("update_objective")
        models.update(dict.fromkeys(_OBJECTIVE_FUNCTIONS, model))
    for name, model in models.items():
        restrictions = (choices or {}).get(name, {})
        if (
            name in hidden
            or (name == "change_intent" and intent_handling != "intent-split")
            or any(not options for options in restrictions.values())
        ):
            continue
        parameters = model.model_json_schema()
        del parameters["properties"]["decision_type"]
        if name in _OBJECTIVE_FUNCTIONS:
            argument, description = _OBJECTIVE_FUNCTIONS[name]
            # The native function supplies the change. Retain only its non-null argument.
            properties = parameters["properties"]
            parameters["properties"] = (
                {
                    argument: next(
                        spec
                        for spec in properties[argument]["anyOf"]
                        if spec["type"] != "null"
                    )
                }
                if argument is not None
                else {}
            )
            if name == "set_intent" and intent_handling == "intent-split":
                description = (
                    "Establish the customer's initial objective. Select `cancel` when the "
                    "customer wants to cancel an order, or `unsupported` when their objective "
                    "falls outside the supported workflow."
                )
            if name == "change_intent":
                parameters["properties"]["intent"]["description"] = (
                    "The customer's new objective. Select `unsupported` when the customer "
                    "switches to a request outside the supported workflow."
                )
        else:
            description = _INTERNAL_DESCRIPTIONS[name]
        for field, options in restrictions.items():
            spec = parameters
            for part in field.split("."):
                spec = spec["properties"][part]
                if "$ref" in spec:
                    spec = parameters["$defs"][spec["$ref"].removeprefix("#/$defs/")]
            spec.pop("const", None)
            spec["enum"] = list(options)
        functions.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )
    for entry in functions:
        function = entry["function"]
        function["strict"] = True
        _strict_parameters(function["parameters"])
    return functions


class OutputRejected(ValueError):
    """Only constant reason codes may cross the private trace boundary."""


def _unique_fields(pairs: list[tuple]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise OutputRejected("duplicate_field")
    return fields


def parse_response(context: ModelInput, response: litellm.ModelResponse) -> Decision:
    """Normalize one advertised function without dispatch or state mutation."""
    if len(response.choices) != 1:
        raise OutputRejected("choice_count")
    (choice,) = response.choices
    message = choice.message
    if message.get("refusal") or message.get("function_call"):
        raise OutputRejected("refusal_or_legacy_call")
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise OutputRejected("tool_count")
    (call,) = calls
    if choice.finish_reason != "tool_calls":
        raise OutputRejected("tool_finish_reason")
    if message.content:
        raise OutputRejected("mixed_content")
    if call.type != "function":
        raise OutputRejected("tool_type")
    name = call.function.name
    if name not in {t["function"]["name"] for t in context.tools}:
        raise OutputRejected("unadvertised_tool")
    arguments = json.loads(call.function.arguments, object_pairs_hook=_unique_fields)
    if not isinstance(arguments, dict) or {"name", "decision_type"} & arguments.keys():
        raise OutputRejected("tool_arguments")
    models = _INTERNAL.get(context.stage, {})
    if name in _OBJECTIVE_FUNCTIONS and "update_objective" in models:
        argument, _ = _OBJECTIVE_FUNCTIONS[name]
        if arguments.keys() != ({argument} if argument is not None else set()):
            raise OutputRejected("tool_arguments")
        return UpdateObjective.model_validate(
            {
                "decision_type": "update_objective",
                "change": _OBJECTIVE_CHANGES.get(name, name),
                **arguments,
            }
        )
    if name == "interpret_confirmation" and context.independent_confirmation:
        if context.stage != "investigate":
            raise OutputRejected("unadvertised_tool")
        if arguments.keys() != {"proposal_index", "reply_index"}:
            raise OutputRejected("tool_arguments")
        return ConfirmationRoute.model_validate(
            {"decision_type": "route_confirmation", **arguments}
        )
    if name == "interpret_proposal_reply" and context.stage == "investigate":
        model = InterpretProposalReply
    else:
        model = models.get(name) if name != "update_objective" else None
    if model is not None:
        if arguments.keys() != model.model_fields.keys() - {"decision_type"}:
            raise OutputRejected("tool_arguments")
        return model.model_validate({"decision_type": name, **arguments})
    if name not in _READ_NAMES.get(context.stage, set()):
        raise OutputRejected("unregistered_function")
    return RequestTool.model_validate(
        {"decision_type": "request_tool", "call": {"name": name, **arguments}}
    )


_TRACE_FIELDS = frozenset(
    {
        "action",
        "call",
        "change",
        "decision_type",
        "email",
        "field",
        "first_name",
        "intent",
        "interpretation",
        "item_id",
        "kind",
        "last_name",
        "name",
        "order_id",
        "product_id",
        "proposal_index",
        "reason",
        "reply_index",
        "summary",
        "user_id",
        "zip",
    }
)


def _redact_arguments(arguments: dict, *, nested: bool = False) -> dict:
    fields = {}
    for key, value in arguments.items():
        if key not in _TRACE_FIELDS:
            fields["<unknown field>"] = "<redacted>"
        elif not nested and key in ("action", "call") and isinstance(value, dict):
            fields[key] = _redact_arguments(value, nested=True)
        elif key == "intent" and value in get_args(Intent):
            fields[key] = value
        else:
            fields[key] = "<redacted>"
    return fields


def _trace_function(response: litellm.ModelResponse) -> tuple[str | None, dict | None]:
    if len(response.choices) != 1 or response.choices[0].message is None:
        return None, None
    calls = response.choices[0].message.get("tool_calls") or []
    if len(calls) != 1 or calls[0].type != "function":
        return None, None
    function = calls[0].function
    if function is None:
        return None, None
    recognized = (
        function.name == "interpret_proposal_reply"
        or function.name in _OBJECTIVE_FUNCTIONS
        or any(function.name in models for models in _INTERNAL.values())
        or any(function.name in names for names in _READ_NAMES.values())
    )
    if not recognized:
        return "<unrecognized>", None
    try:
        arguments = json.loads(function.arguments, object_pairs_hook=_unique_fields)
    except (ValueError, TypeError, RecursionError):
        return function.name, None
    return function.name, _redact_arguments(arguments) if isinstance(
        arguments, dict
    ) else None


def infer(context: ModelInput) -> tuple[Decision | None, InferenceRecord]:
    """One bounded attempt. The orchestrator owns retries and state changes."""
    if context.stage not in _INTERNAL or not context.tools:
        raise ValueError("No functions available for inference")
    model = model_name()
    start = perf_counter()
    try:
        response = litellm.completion(
            model=model,
            messages=context.messages,
            tools=context.tools,
            tool_choice="required",
            parallel_tool_calls=False,
            max_completion_tokens=512,
            timeout=30,
            num_retries=0,
            caching=False,
            **chat_options(model),
        )
    except APIError:
        return None, InferenceRecord(
            stage=context.stage,
            model=model,
            latency_seconds=perf_counter() - start,
            error="provider_error",
        )
    elapsed = perf_counter() - start
    decision = None
    rejection = None
    try:
        decision = parse_response(context, response)
    except OutputRejected as exc:
        rejection = str(exc)
    except ValidationError as exc:
        rejection = (
            "schema_"
            + exc.errors(include_input=False, include_context=False)[0]["type"]
        )
    except json.JSONDecodeError:
        rejection = "invalid_json"
    except (ValueError, TypeError, AttributeError, RecursionError):
        rejection = "invalid_structure"
    usage = response.get("usage")
    cost = None
    if usage:
        try:
            cost = litellm.completion_cost(model=model, completion_response=response)
        except (APIError, KeyError, TypeError, ValueError):
            # A missing price must not invalidate an otherwise usable decision.
            cost = None
    function_name, arguments = _trace_function(response)
    normalized = None
    if decision is not None:
        normalized = _redact_arguments(decision.model_dump(exclude_none=True))
        normalized["decision_type"] = decision.decision_type
        if isinstance(decision, UpdateObjective):
            normalized["change"] = decision.change
    return decision, InferenceRecord(
        stage=context.stage,
        model=model,
        latency_seconds=elapsed,
        prompt_tokens=usage.get("prompt_tokens") if usage else None,
        completion_tokens=usage.get("completion_tokens") if usage else None,
        cost_usd=cost,
        error=None if decision else "invalid_output",
        decision_type=decision.decision_type if decision else None,
        rejection=rejection,
        function_name=function_name,
        redacted_arguments=arguments,
        normalized_decision=normalized,
        rejection_detail=rejection,
    )
